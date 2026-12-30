"""Lossy last resort. The caller must verify overflow and T3 opt-in first."""
import hashlib
import json
import re

from .artifacts import bm25_scores
from .classifier import estimate_messages, estimate_tokens, parts
from .config import Over1MRescueError


def _split_evidence(text):
    # The real prompts mention all three labels in the preamble. Their actual
    # payload is a trailing JSON object. Replace only the interior of its array.
    start = None
    for candidate in re.finditer(r'(?m)^[ \t]*\{\s*"Query"\s*:', text):
        start = candidate.start()
    if start is not None:
        try:
            payload = json.loads(text[start:])
            entries = payload["工具调用结果"]
            answer = payload["待评估答案"]
            key = re.search(r'"工具调用结果"\s*:\s*\[', text[start:])
            if not key or not isinstance(entries, list) or not isinstance(answer, str):
                raise ValueError
            left = start + key.end()
            _, right = json.JSONDecoder().raw_decode(text, left - 1)
            rows = [json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in entries]
            return text[:left], rows, ",", text[right - 1:], answer
        except (KeyError, TypeError, ValueError):
            raise Over1MRescueError("Invalid citation payload") from None
    q = text.rfind("【Query】")
    tool = text.find("【工具调用结果】", q)
    a = text.find("【待评估答案】", tool)
    if not 0 <= q < tool < a:
        raise Over1MRescueError("Missing citation boundaries")
    left = tool + len("【工具调用结果】")
    evidence = text[left:a]
    if evidence.lstrip().startswith("["):
        try:
            rows = json.loads(evidence)
            if isinstance(rows, list):
                return (text[:left] + "[", [json.dumps(e, ensure_ascii=False) for e in rows],
                        ",", "]" + text[a:], text[a:])
        except ValueError:
            pass
    rows = re.split(r'\n\s*\n|\n(?=(?:\[|【|#{1,3} |source_id|tool\b|\d+[.)]))', evidence)
    return text[:left], rows, "\n\n", text[a:], text[a:]


_URL = re.compile(r'https?://[^\s<>"\]\\)]+')
_ID = re.compile(r'(?:source_id|citation_id|\bid)["\']?\s*[:=]\s*["\']?([\w.-]+)|\[\[?([\w.-]+)\]\]?')


def _ids(entry):
    return {a or b for a, b in _ID.findall(entry)}


def compact_s7_citation_eval(text, target_tokens=850_000):
    """Keep whole tool entries in source order, preferring exact cited IDs."""
    if estimate_tokens(text) <= target_tokens:
        return text
    prefix, rows, separator, suffix, answer = _split_evidence(text)
    budget = target_tokens - estimate_tokens(prefix + suffix)
    if budget < 0:
        raise Over1MRescueError("Protected citation instructions exceed target")
    ids, urls = _ids(answer), set(_URL.findall(answer))
    if not rows:
        return prefix + suffix
    scores = bm25_scores(answer, rows)
    priority = [(len(ids.intersection(_ids(row))), len(urls.intersection(_URL.findall(row))), score)
                for row, score in zip(rows, scores)]
    chosen: list[int] = []
    for index in sorted(range(len(rows)), key=priority.__getitem__, reverse=True):
        cost = estimate_tokens(rows[index]) + (estimate_tokens(separator) if chosen else 0)
        if cost <= budget:
            chosen.append(index)
            budget -= cost
    if rows and not chosen:
        raise Over1MRescueError("No complete citation evidence fits")
    return prefix + separator.join(rows[i] for i in sorted(chosen)) + suffix


def _extract(text, query, limit):
    """Rank short line groups, including bounded windows of unbroken dumps."""
    chunks = []
    pos = 0
    while pos < len(text):
        end = text.rfind("\n", pos + 500, pos + 1500)
        end = end + 1 if end >= 0 else pos + 1500
        chunks.append(text[pos:end])
        pos = end
    scores = bm25_scores(query, chunks)
    selected = []
    for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        if scores[i] <= 0 or limit <= 0:
            break
        cost = estimate_tokens(chunks[i]) + 15
        if cost <= limit:
            selected.append(i)
            limit -= cost
    return "".join(f"\n[excerpt {i}]\n{chunks[i]}" for i in sorted(selected))


def _text(content):
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in parts(content) if p.get("type") == "text")


def compact_s8_agent_loop(messages, keep_recent=4, target_tokens=850_000):
    """Preserve tool call pairing and protect recent messages except giant dumps."""
    result = list(messages)
    query = next((_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
    seen: dict[str, int] = {}
    giant = []
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        raw = (content if isinstance(content, str) else json.dumps(
            content, sort_keys=True, ensure_ascii=False)).encode()
        digest = hashlib.sha256(raw).hexdigest()
        latest = seen.setdefault(digest, i)
        recent = i >= len(messages) - keep_recent
        if not recent and latest != i:
            result[i] = dict(msg, content=f"[duplicate tool output: message={latest}, sha256={digest}]")
            continue
        body = _text(content)
        data = raw if isinstance(content, str) else body.encode()
        huge = len(data) > 400_000
        if not huge and (recent or len(data) <= 8192):
            continue
        head = data[:2048].decode(errors="ignore")
        tail = data[-2048:].decode(errors="ignore")
        pointer = f"\n[tool output masked: message={i}, bytes={len(raw)}, sha256={digest}]\n"
        other = [p for p in parts(content) if p.get("type") != "text"]
        preview = head + pointer + tail
        if other:
            preview = [{"type": "text", "text": preview}, *other]
        result[i] = dict(msg, content=preview)
        if huge and query:
            giant.append((i, body, head + pointer, tail, other))
    budget = target_tokens - estimate_messages(result)
    if budget < 0:
        raise Over1MRescueError("Protected agent context exceeds target")
    for i, body, prefix, tail, other in giant:
        excerpt = _extract(body, query, min(64_000, budget // len(giant)))
        preview = prefix + excerpt + tail
        result[i]["content"] = [{"type": "text", "text": preview}, *other] if other else preview
    if estimate_messages(result) > target_tokens:
        raise Over1MRescueError("Tool extracts exceed target")
    return result
