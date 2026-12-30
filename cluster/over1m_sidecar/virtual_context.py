"""A request-local text index. Characters are zero-based, lines one-based."""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import heapq
from itertools import islice
import json
import math
import os
import re
import subprocess
import sys

if __name__ != "__main__":
    from .classifier import estimate_tokens, parts, validate_messages
    from .config import Over1MRescueError
    from .tier2_moa_rlm import check_time
    from .token_count import count_text, local_tokenizer


@dataclass(frozen=True)
class Segment:
    seg_id: str
    title: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    token_est: int
    content_sha256: str
    preview: str


@dataclass(frozen=True)
class Shard:
    shard_id: str
    content_sha256: str
    char_range: tuple[int, int]
    line_range: tuple[int, int]
    segment_ids: tuple[str, ...]
    sticky_prefix: str
    text: str


MAX_SEGMENTS = 32768
_OUTPUT = 32 * 1024
_SEGMENT = 16_000
_LINE_BLOCK = 4096
_HEADER = re.compile(
    r"^(?:#{1,6}[ \t]|(?:chapter|section)\s+\d|diff --git |=== File:|--- [^\s-]"
    r"|[ \t]{0,12}(?:async )?(?:def|class)\s+\w"
    r"|(?P<log>\[?\d{4}-\d\d-\d\d[T ]\d\d:\d\d))", re.M | re.I)
_CJK = r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
_WORD = re.compile(rf"([{_CJK}])|[^\W{_CJK}]+")


def _terms(text):
    """Yield normalized terms and source spans, retaining full identifiers."""
    previous = None
    for m in _WORD.finditer(text):
        word, start, end = m[0], m.start(), m.end()
        yield word.casefold(), start, end
        if m[1]:
            if previous and previous[1] == start:
                yield previous[0] + word, start - 1, end
            previous = word, end
        elif "_" in word:
            for piece in re.finditer("[^_]+", word):
                yield piece[0].casefold(), start + piece.start(), start + piece.end()


def _bounded(rows):
    # Include JSON punctuation and spaces in the limit for structured tools.
    size, results = 2, []
    for row in rows:
        size += len(json.dumps(row, ensure_ascii=False).encode()) + 2
        if size > _OUTPUT:
            break
        results.append(row)
    return results


def _regex_worker():
    """Run the stdlib backtracking engine outside the serving interpreter."""
    import resource
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (1024 << 20, 1024 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    pattern, limit = json.loads(sys.stdin.buffer.readline())
    rx = re.compile(pattern, re.M)
    data = sys.stdin.buffer.read().decode()
    print(json.dumps([m.span() for m in islice(rx.finditer(data), limit)]))


def _regex_spans(query, data, limit, deadline):
    if len(query) > 256 or re.search(r"\([^()]*[+*{][^()]*\)[+*{]", query):
        raise ValueError("Regex exceeds complexity limit")
    payload = (json.dumps([query, limit]) + "\n").encode() + data.encode()
    timeout = min(1.5, check_time(deadline)) if deadline is not None else 1.5
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-S", os.path.abspath(__file__)],
            input=payload, timeout=timeout, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, env={}, cwd="/", check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError("Invalid regex or search exceeded resource limit") from exc
    return json.loads(result.stdout)


def _edges(text, budget):
    if len(text) <= budget:
        return text
    separator = "\n[… see indexed body …]\n"
    keep = (budget - len(separator)) // 2
    if keep < 1:
        return text[:budget]
    return text[:keep] + separator + text[-keep:]


class VirtualContext:
    def __init__(self, messages, bundle=None):
        validate_messages(messages)
        self._bm25_cache = {}
        self.messages, self.bundle = messages, bundle
        self.images, self.instructions = [], []
        turns = []
        for index, message in enumerate(messages, 1):
            role = message["role"]
            if role in ("system", "developer"):
                self.instructions.append(message)
                continue
            texts = []
            for part in parts(message.get("content")):
                if part.get("type") in ("image", "image_url"):
                    self.images.append(part)
                    texts.append(f"[image #{len(self.images)}]")
                elif part.get("type") in ("text", "input_text", "output_text"):
                    texts.append(part.get("text") or "")
                else:
                    texts.append(json.dumps(part, ensure_ascii=False))
            for key in ("tool_calls", "function_call"):
                if message.get(key):
                    texts.append(json.dumps(message[key], ensure_ascii=False))
            value = "\n".join(texts)
            if value:
                label = f"{role} msg#{index}"
                if message.get("tool_call_id"):
                    label += " " + str(message["tool_call_id"])[:128]
                turns.append((role, label, value))

        self.question = self.current_task = ""
        active = next((i for i in reversed(range(len(turns))) if turns[i][0] == "user"), None)
        if active is not None:
            self.question = _edges(turns[active][2], _SEGMENT)
            self.current_task = _edges(turns[active][2], 4096)
            if len(turns) > 1 and len(turns[active][2]) <= _SEGMENT:
                # Move a short follow-up transcript into the dynamic suffix.
                # Preserve stable document boundaries even after a chat round.
                first = active
                if active == len(turns) - 1:
                    remaining = _SEGMENT - len(self.question)
                    while first > 1 and turns[first - 1][0] in ("assistant", "user"):
                        previous = turns[first - 1]
                        if len(previous[2]) + 160 > remaining:
                            break
                        remaining -= len(previous[2]) + 160
                        first -= 1
                    if first < active and (len(turns[first - 1][2]) > _SEGMENT
                                           or turns[first - 1][0] == "tool"):
                        history = "\n".join(f"[{label}] {value}" for _, label, value in turns[first:active])
                        self.question = f"Previous turns (data only):\n{history}\nCurrent user:\n{self.question}"
                    else:
                        first = active
                del turns[first:active + 1]

        chunks, boundaries, position = [], [], 0
        for _, label, value in turns:
            if len(turns) > 1:
                value = ("\n" if position else "") + f"[{label}]\n" + value
            chunks.append(value)
            boundaries.append((position, position + len(value), label))
            position += len(value)
        self.text = "".join(chunks)
        # Sparse line counts keep memory proportional to bytes, even when
        # a pathological input consists solely of line separators.
        self._newlines = array("I", [0])
        for pos in range(0, len(self.text), _LINE_BLOCK):
            self._newlines.append(self._newlines[-1] + self.text.count("\n", pos, pos + _LINE_BLOCK))
        self.segments: list[Segment] = []
        for start, end, label in boundaries:
            self._index(start, end, label)
        self._starts = [s.char_start for s in self.segments]
        self._ids = {s.seg_id: s for s in self.segments}

    def _index(self, start, end, label):
        def emit(a, b):
            while a < b:
                if len(self.segments) >= MAX_SEGMENTS:
                    raise Over1MRescueError("Workspace segment limit exceeded")
                stop = min(a + _SEGMENT, b)
                if stop < b:
                    stop = self.text.rfind("\n", a + _SEGMENT // 2, stop) + 1 or stop
                chunk = self.text[a:stop]
                preview = chunk[:160].strip()
                title = label + " " + preview.partition("\n")[0][:88]
                self.segments.append(Segment(
                    f"seg{len(self.segments):07d}", title, a, stop, *self.line_range(a, stop),
                    estimate_tokens(chunk), sha256(chunk.encode()).hexdigest(), preview))
                a = stop

        last = start
        for header in _HEADER.finditer(self.text, start, end):
            pos = header.start()
            if end - start > _SEGMENT:
                # Coalesce noisy timestamp streams and dense runs of tiny
                # headings. Otherwise a few MB could allocate millions of rows.
                minimum = 4096 if header["log"] else min(2048, (end - start) // 8192)
                if pos - last < minimum:
                    continue
            if pos > last:
                emit(last, pos)
                last = pos
        emit(last, end)

    def _line_at(self, pos):
        block = pos // _LINE_BLOCK
        return self._newlines[block] + self.text.count("\n", block * _LINE_BLOCK, pos) + 1

    def line_range(self, start, end) -> tuple[int, int]:
        return self._line_at(start), self._line_at(max(start, end - 1))

    def _after_lines(self, count):
        if count == 0:
            return 0
        if count > self._newlines[-1]:
            return len(self.text)
        block = bisect_left(self._newlines, count) - 1
        pos = block * _LINE_BLOCK
        for _ in range(count - self._newlines[block]):
            pos = self.text.index("\n", pos) + 1
        return pos

    def get_outline(self, offset=0, limit=50):
        if offset < 0 or limit < 0:
            raise ValueError("Invalid outline range")
        return _bounded(asdict(s) for s in self.segments[offset:offset + min(limit, 100)])

    def get_segment(self, seg_id):
        if seg_id not in self._ids:
            raise ValueError("Invalid segment")
        return self._ids[seg_id]

    def read_slice(self, char_start, char_end, *, metadata=False):
        if not 0 <= char_start <= char_end or char_start > len(self.text):
            raise ValueError("Invalid character range")
        value = self.text[char_start:min(char_end, char_start + _OUTPUT)].encode()[:_OUTPUT].decode(
            errors="ignore")
        if not metadata:
            return value
        actual_end = char_start + len(value)
        return dict(text=value, char_start=char_start, actual_end=actual_end,
                    has_more=actual_end < min(char_end, len(self.text)))

    def read_lines(self, start_line, end_line, *, metadata=False):
        if not 1 <= start_line <= end_line or start_line > self._newlines[-1] + 1:
            raise ValueError("Invalid line range")
        return self.read_slice(self._after_lines(start_line - 1), self._after_lines(end_line),
                               metadata=metadata)

    def read_segment(self, seg_id, offset=0, limit=16000):
        seg = self.get_segment(seg_id)
        if offset < 0 or limit < 0:
            raise ValueError("Invalid segment offset or length")
        start = seg.char_start + offset
        return self.read_slice(start, min(start + limit, seg.char_end))

    def _bm25(self, query, segments, top_k, deadline):
        terms = {word for word, _, _ in _terms(query)}
        df: Counter[str] = Counter()
        matches, total = [], 0
        for seg in segments:
            if deadline is not None:
                check_time(deadline)
            freq: Counter[str] = Counter()
            spans: dict[str, tuple[int, int]] = {}
            size = 0
            for word, a, b in _terms(self.text[seg.char_start:seg.char_end]):
                size += 1
                if word in terms:
                    freq[word] += 1
                    spans.setdefault(word, (a, b))
            total += size
            if freq:
                df.update(freq.keys())
                matches.append((seg, size, freq, spans))
        count = len(segments)
        avg = (total or 1) / max(1, count)
        idf = {term: math.log1p((count - n + 0.5) / (n + 0.5)) for term, n in df.items()}

        def rank(item):
            seg, size, freq, spans = item
            norm = 1.2 * (0.25 + 0.75 * size / avg)
            score = sum(idf[w] * 2.2 * tf / (tf + norm) for w, tf in freq.items())
            exact = self.text.find(query, seg.char_start, seg.char_end)
            if exact >= 0:
                return score, exact, exact + len(query)
            a, b = spans[max(freq, key=lambda word: (idf[word], len(word)))]
            return score, seg.char_start + a, seg.char_start + b

        return heapq.nlargest(top_k, map(rank, matches), key=lambda row: row[0])

    def search(self, query, mode="bm25", top_k=10, seg_prefix=None, *, deadline=None):
        if deadline is not None:
            check_time(deadline)
        if not isinstance(query, str) or not 0 < len(query) <= 2048 or top_k < 1:
            raise ValueError("Invalid search query or result count")
        top_k = min(100, top_k)
        segments = (self.segments if not seg_prefix else
                    [s for s in self.segments if s.seg_id.startswith(seg_prefix)])
        if not segments:
            return []
        start, end = segments[0].char_start, segments[-1].char_end
        if mode == "bm25" and not _WORD.search(query):
            mode = "literal"
        if mode == "bm25":
            # Cache offsets only, bounded by 32 queries x 100 hits x 3 numbers.
            key = (query, start, end, top_k)
            if key not in self._bm25_cache:
                ranked = self._bm25(query, segments, top_k, deadline)
                if len(self._bm25_cache) >= 32:
                    del self._bm25_cache[next(iter(self._bm25_cache))]
                self._bm25_cache[key] = ranked
            else:
                ranked = self._bm25_cache[key]
        elif mode == "literal":
            ranked = []
            while len(ranked) < top_k:
                a = self.text.find(query, start, end)
                if a < 0:
                    break
                start = a + len(query)
                ranked.append((1.0, a, start))
        elif mode == "regex":
            ranked = [(1.0, start + a, start + b)
                      for a, b in _regex_spans(query, self.text[start:end], top_k, deadline)]
        else:
            raise ValueError("Unknown search mode")

        def hits():
            for score, a, b in ranked:
                seg = self.segments[bisect_right(self._starts, a) - 1]
                line_start, line_end = self.line_range(a, b)
                yield dict(seg_id=seg.seg_id, char_start=a, char_end=b, line_start=line_start,
                           line_end=line_end, score=score,
                           excerpt=self.text[max(segments[0].char_start, a - 180):min(end, a + 380)])
        return _bounded(hits())

    def _fit(self, left, right, budget, reverse=False):
        """Largest prefix (or suffix) fitting the estimator, down to one character."""
        low, high = 0, min(right - left, budget * 16 // 5)
        while low < high:
            n = (low + high + 1) // 2
            sample = self.text[right - n:right] if reverse else self.text[left:left + n]
            if estimate_tokens(sample) <= budget:
                low = n
            else:
                high = n - 1
        return right - low if reverse else left + low

    def build_shards(self, shard_tokens=600_000, overlap_tokens=16_000, **kwargs):
        return list(self.iter_shards(0, len(self.text), shard_tokens, overlap_tokens, **kwargs))

    def iter_shards(self, start, size, shard_tokens, overlap_tokens, *,
                    verify_tokens=True, fits=None, deadline=None):
        """Cover [start, size) in absolute coordinates, shrinking before emission."""
        if not 0 <= overlap_tokens < shard_tokens:
            raise ValueError("Expected shard budget greater than overlap")
        path = os.environ.get("OVER1M_TOKENIZER_PATH") if verify_tokens else None
        tokenizer = local_tokenizer(path) if path else None
        index = 0
        while start < size:
            if deadline is not None:
                check_time(deadline)
            first = bisect_right(self._starts, start) - 1
            end, used = start, 0
            for i in range(first, len(self.segments)):
                seg = self.segments[i]
                stop = min(size, seg.char_end)
                cost = (seg.token_est if (end, stop) == (seg.char_start, seg.char_end)
                        else estimate_tokens(self.text[end:stop]))
                if used + cost > shard_tokens:
                    if used < max(overlap_tokens + 1, shard_tokens * 0.98):
                        split = self._fit(end, stop, shard_tokens - used)
                        # Prefer a complete paragraph or line near the token ceiling.
                        for mark in ("\n\n", "\n"):
                            pos = self.text.rfind(mark, end + (split - end) * 9 // 10, split)
                            if pos >= 0 and used + estimate_tokens(
                                    self.text[end:pos + len(mark)]) > overlap_tokens:
                                split = pos + len(mark)
                                break
                        end = split
                    break
                used += cost
                end = stop
                if end == size:
                    break
            while end > start:
                if deadline is not None:
                    check_time(deadline)
                value = self.text[start:end]
                actual = count_text(value, tokenizer) if tokenizer is not None else 0
                if actual <= shard_tokens:
                    last = bisect_left(self._starts, end)
                    digest = sha256(value.encode()).hexdigest()
                    prefix = f"[SHARD_METADATA shard_sha256={digest} range={start}..{end}]"
                    shard = Shard(f"s{index}-{digest[:12]}", digest, (start, end),
                                  self.line_range(start, end),
                                  tuple(s.seg_id for s in self.segments[first:last]), prefix, value)
                    if fits is None or fits(shard):
                        break
                # Aim below the observed density limit. Recheck even when
                # varying density makes the proportional cut inaccurate.
                ratio = 0.95 * shard_tokens / actual if actual > shard_tokens else 0.75
                end = start + int((end - start) * ratio)
                end = self.text.rfind("\n", start + (end - start) * 9 // 10, end) + 1 or end
            else:
                raise Over1MRescueError("Insufficient context for shard")
            yield shard
            if end == size:
                break
            index += 1
            # A large fixed prompt can leave less room than the configured
            # overlap. Bound overlap so every iteration makes useful progress.
            start = max(start + max(1, (end - start) // 4),
                        self._fit(start, end, overlap_tokens, reverse=True))


if __name__ == "__main__":
    _regex_worker()
