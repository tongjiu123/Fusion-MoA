"""Request-local instructions and image handles over a content-addressed text index."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field, replace

_WORD = re.compile(r"[A-Za-z]{2,}|[0-9]+(?:\.[0-9]+)?|[\u3400-\u9fff]")
_STOP = set("the and for from with this that are has have can all any not its one two or as at by an of in is to on it be if should must check checks criterion criteria rubric description score item".split())
_LIMIT = 60000


def bm25_scores(query, documents):
    """BM25 over bounded evidence units. Retain numbers as independent terms."""
    terms = set(_WORD.findall(query.lower())) - _STOP
    if not terms or not documents:
        return [0.0] * len(documents)
    counts, lengths = [], []
    df: Counter[str] = Counter()
    for text in documents:
        words = _WORD.findall(text.lower())
        freq = Counter(word for word in words if word in terms)
        counts.append(freq)
        lengths.append(len(words))
        df.update(freq.keys())
    n = len(documents)
    mean = sum(lengths) / n or 1
    weights = {word: math.log(1 + (n - k + 0.5) / (k + 0.5)) *
               (2 if word[0].isdigit() else 1) for word, k in df.items()}
    return [sum(weights[w] * v * 2.2 / (v + 1.2 * (0.25 + 0.75 * size / mean))
                for w, v in freq.items()) for size, freq in zip(lengths, counts)]


def _excerpt(text, terms):
    """Center a short tool result on the first exact query match."""
    start = 0
    if len(text) > 4000 and terms:
        for match in _WORD.finditer(text):
            if match[0].lower() in terms:
                start = max(0, min(len(text) - 4000, match.start() - 1200))
                break
    return text[start:start + 4000]


def _chunks(text):
    start = 0
    while start < len(text):
        end = start + _LIMIT
        if end < len(text):
            end = text.rfind("\n", start + _LIMIT // 2, end) + 1 or end
        yield start, text[start:end]
        start = end


@dataclass
class ArtifactBundle:
    sha256: str = ""
    text_sha256: str = ""
    task_instructions: str = ""
    rubric_items: list[str] = field(default_factory=list)
    sheets: dict = field(default_factory=dict)
    csv_files: dict = field(default_factory=dict)
    pdf_pages: dict = field(default_factory=dict)
    text_sections: dict = field(default_factory=dict)
    _units: list = field(default_factory=list, repr=False)

    def toc(self):
        lines = []
        for kind, data in (("sheet", self.sheets), ("csv", self.csv_files)):
            for name, table in data.items():
                header = " | ".join(table["headers"][:12])[:200]
                lines.append(f'{kind} {name}: {table["row_count"]} rows, {header}')
        lines.append(f"PDF pages: {len(self.pdf_pages)}")
        for key, page in self.pdf_pages.items():
            lines.append(f'page {key}: {page["text"].strip()[:80]}')
        lines.extend("text " + k for k in self.text_sections)
        return "\n".join(lines)

    def rank(self, query, top_k=6, scope=""):
        scope = scope.lower().strip()
        scope = {"pdf": "page", "pages": "page", "sheets": "sheet", "all": ""}.get(scope, scope)
        units = [u for u in self._units if not scope or scope == u["kind"]
                 or scope in u["coordinate"].lower()]
        # Score the evidence itself. Labels with generic page numbers can create
        # spurious numeric matches when the query specifies a monetary value.
        scores = bm25_scores(query, [u["text"] for u in units])
        terms = set(_WORD.findall(query.lower())) - _STOP
        return [dict(units[i], score=scores[i], excerpt=_excerpt(units[i]["text"], terms))
                for i in sorted(range(len(units)), key=scores.__getitem__, reverse=True)[:max(0, top_k)]]

    def _add(self, kind, name, text, page_id=None):
        line = 1
        for start, chunk in _chunks(text):
            label = f"{kind} {name}"
            if kind in ("sheet", "csv"):
                label += f" line {line}"
                line += chunk.count("\n")
            elif start:
                label += f" offset {start}"
            self._units.append(dict(kind=kind, coordinate=label, text=chunk, page_id=page_id))


_RUBRIC = re.compile(r"<(rubric_items?|criteria)\b[^>]*>(.*?)</\1>", re.S | re.I)
_MARKERS = re.compile(
    r"^(?:Sheet (?P<sheet>[^\n]+?);\s*state=[^\n]*|=== Sheet:\s*(?P<alt>[^\n]+?)\s*==="
    r"|PDF page (?P<page>\d+)/\d+[^\n]*|### (?P<csv>[^\n]+?\.csv)\s*$"
    r"|#{2,3} (?P<section>[^\n]+))", re.M | re.I)
_FORMULAS = re.compile(r'\{\s*"version"\s*:\s*"xlsx-(?:exact-formulas-v1|row-formulas-v2)"')
_CELL = re.compile(r"(?:^| \| )([A-Z]{1,3})(\d+)=")
_REF = re.compile(r"""([A-Z]{1,3})(\d+)=['"](@[FR]\d+)['"]""")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _hash_image(digest, part):
    """Hash metadata and URL separately without serializing an image-sized object."""
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else image
    if isinstance(url, str):
        detail = {k: v for k, v in image.items() if k != "url"} if isinstance(image, dict) else None
        info = dict(part, image_url=detail)
    else:
        url, info = "", part
    metadata = _json(info).encode()
    digest.update(b"I" + len(metadata).to_bytes(8, "big"))
    digest.update(metadata)
    digest.update(len(url).to_bytes(8, "big"))
    for offset in range(0, len(url), 65536):
        digest.update(url[offset:offset + 65536].encode())


def _prepare(messages):
    """Separate request-specific prompts before hashing, even for embedded rubrics."""
    if isinstance(messages, dict):
        messages = messages["messages"]
    instructions, body = [], []
    items: list[str] = []

    def extract(match):
        content = match[2].strip()
        if match[1] != "rubric_item" and "[" in content:
            try:
                parsed, end = json.JSONDecoder().raw_decode(content, content.index("["))
                if isinstance(parsed, list):
                    items.extend(map(_json, parsed))
                    return content[:content.index("[")] + content[end:]
            except ValueError:
                pass
        items.append(content)
        return ""

    for message in messages:
        content = message.get("content") or ""
        parts = [{"text": content}] if isinstance(content, str) else content
        for i, part in enumerate(parts):
            if part.get("type") == "image_url":
                body.append(part)
                continue
            text = part.get("text", "")
            if message.get("role") in ("system", "developer"):
                instructions.append(text)
                continue
            if text.startswith(("## Evaluation Criteria", "You are an expert evaluator assessing")):
                instructions.append(_RUBRIC.sub(extract, text))
                continue
            if text.startswith("<original_task_instructions>"):
                text = _RUBRIC.sub(extract, text)
                closing = "</original_task_instructions>"
                task, sep, payload = text.partition(closing)
                instructions.append(task + sep)
                text = payload.strip()
                if len(text) < 1024 and "follows in this same user message" in text:
                    instructions.append(text)
                    continue
                if not text:
                    continue
            if i == 0 and len(parts) > 1 and text.startswith('{"task"'):
                try:
                    obj = json.loads(text)
                    checks = obj.get("checks", [])
                    if isinstance(checks, list):
                        items.extend(map(_json, checks))
                        obj.pop("checks", None)
                    instructions.append(_json(obj))
                    continue
                except ValueError:
                    pass
            if "<rubric_item" in text or "<criteria>" in text:
                text = _RUBRIC.sub(extract, text)
                if not text.strip():
                    continue
            if text:
                body.append(text)
    if not items:
        # Keep question boundaries visible to the synthesizer even when the only
        # user turn is a long free-form document. The whole body remains indexed.
        blocks = [part for part in body if isinstance(part, str)]
        if blocks:
            first, last = blocks[0], blocks[-1]
            instructions.append(first[:4096])
            if len(blocks) > 1:
                instructions.append(last[-4096:])
            elif len(last) > 4096:
                instructions.append(last[max(4096, len(last) - 4096):])
    full, plain = hashlib.sha256(), hashlib.sha256()
    images = []
    for part in body:
        if isinstance(part, str):
            data = part.encode()
            tag = b"T" + len(data).to_bytes(8, "big")
            for digest in (full, plain):
                digest.update(tag)
                digest.update(data)
        else:
            images.append(part)
            _hash_image(full, part)
            plain.update(b"I")
    return full.hexdigest(), plain.hexdigest(), instructions, items, body, images


def _unique(data, name):
    if name not in data:
        return name
    i = 2
    while f"{name}#{i}" in data:
        i += 1
    return f"{name}#{i}"


def _rows(text):
    for line in text.splitlines():
        if not line.strip() or line.startswith("Columns "):
            continue
        cells = _CELL.split(line)
        if len(cells) > 1:
            yield [v.strip().strip("'") for v in cells[3::3]]
        elif "\t" in line:
            parts = line.split("\t")
            yield parts
        else:
            yield line.split(" | ")


def _expand(text, bundle, output):
    """Resolve literal formula tokens and row templates without executing formulas."""
    match = _FORMULAS.search(text)
    if not match:
        return text
    try:
        obj, end = json.JSONDecoder().raw_decode(text, match.start())
    except ValueError:
        return text
    if not text[end:].strip() and isinstance(obj.get("sheets"), dict):
        for name, rows in obj["sheets"].items():
            if isinstance(rows, dict):
                cells = rows.get("cells", rows)
                if isinstance(cells, dict):
                    serialized = "\n".join(f"{k}={v}" for k, v in cells.items())
                    _table(bundle, "sheet", output + name, serialized)
    formulas = obj.get("formula_pool", obj.get("formulas", {}))
    templates = obj.get("row_formula_pool", {})
    if not isinstance(formulas, dict) or not isinstance(templates, dict):
        return text
    if formulas and not text[end:].strip() and not obj.get("sheets"):
        _table(bundle, "sheet", output + "formulas",
               "\n".join(f"{k}={v}" for k, v in formulas.items()))
    remaining = max(2 * len(text), 65536)

    def repl(m):
        nonlocal remaining
        formula = formulas.get(m[3], templates.get(m[3]))
        if not isinstance(formula, str) or len(formula) > remaining:
            return m[0]
        remaining -= len(formula)
        if m[3] in templates:
            formula = formula.replace("{row}", m[2])
        return f"{m[1]}{m[2]}={formula}"

    return text[:end] + _REF.sub(repl, text[end:])


def _table(bundle, kind, name, text):
    tables = bundle.sheets if kind == "sheet" else bundle.csv_files
    name = _unique(tables, name)
    if kind == "csv":
        reader = csv.reader(io.StringIO(text.lstrip("\r\n")))
        headers = next(reader, [])
        rows = [row for row in reader if row]
    else:
        rows = list(_rows(text))
        headers = next((row for row in rows[:12] if len(row) > 1), rows[0] if rows else [])
    tables[name] = dict(headers=headers, rows=rows, row_count=len(rows))
    bundle._add(kind, name, text)


class ArtifactParser:
    def parse(self, messages):
        return self._resolve(_prepare(messages))

    def _resolve(self, prepared, index=None):
        full, plain, instructions, items, body, images = prepared
        if index is None:
            index = self._index(body)
        pages = {}
        for key, entry in index.pdf_pages.items():
            n = entry.get("image_index")
            pages[key] = dict(text=entry["text"], image_url=images[n] if n is not None else None)
        return replace(index, sha256=full, text_sha256=plain, task_instructions="\n".join(instructions),
                       rubric_items=items, pdf_pages=pages)

    def _index(self, body):
        bundle = ArtifactBundle()
        output, pending, image = "", None, 0
        tiled: list[str] = []

        def section(name, text):
            if not text.strip():
                return
            key = _unique(bundle.text_sections, output + name[:100])
            bundle.text_sections[key] = text
            bundle._add("text", key, text)

        for part in body:
            if isinstance(part, dict):
                if tiled or pending:
                    for key in tiled or [str(pending)]:
                        bundle.pdf_pages[key]["image_index"] = image
                else:
                    key = _unique(bundle.pdf_pages, output + str(image + 1))
                    bundle.pdf_pages[key] = dict(text="", image_index=image)
                pending, tiled, image = None, [], image + 1
                continue
            if part.startswith("BEGIN OUTPUT "):
                output = part[13:45].strip() + "/"
            if pending and part.startswith("Workbook page "):
                tiled.append(pending)
                bundle.pdf_pages[pending]["text"] += "\n" + part
                continue
            text = _expand(part, bundle, output)
            marks = list(_MARKERS.finditer(text))
            section("document", text[:marks[0].start()] if marks else text)
            for i, match in enumerate(marks):
                stop = marks[i + 1].start() if i + 1 < len(marks) else len(text)
                value = text[match.end():stop].lstrip("\r\n")
                if match["sheet"] or match["alt"]:
                    _table(bundle, "sheet", output + (match["sheet"] or match["alt"]), value)
                elif match["csv"]:
                    _table(bundle, "csv", output + match["csv"], value)
                elif match["page"]:
                    pending = _unique(bundle.pdf_pages, output + match["page"])
                    bundle.pdf_pages[pending] = dict(text=text[match.start():stop])
                else:
                    section(match["section"], text[match.start():stop])
        for key, page in bundle.pdf_pages.items():
            bundle._add("page", key, page["text"], page_id=key)
        return bundle


class ArtifactIndexCache:
    """Bounded TTL/LRU. No image data, caller instructions or rubric stored."""
    def __init__(self, max_items=32, ttl_seconds=1800):
        self.max_items = max_items
        self.ttl_seconds = ttl_seconds
        self.hits = self.misses = self.text_hits = self.text_misses = 0
        self.saved_ms = self.text_saved_ms = 0.0
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        self._parser = ArtifactParser()

    def get_or_parse(self, messages):
        prepared = _prepare(messages)
        full, plain, _, _, body, _ = prepared
        with self._lock:
            entry = self._entries.pop(plain, None)
            if entry and time.monotonic() - entry[0] < self.ttl_seconds:
                created, previous, index, elapsed = entry
                self._entries[plain] = (created, full, index, elapsed)
                self.text_hits += 1
                self.text_saved_ms += elapsed
                if previous == full:
                    self.hits += 1
                    self.saved_ms += elapsed
                else:
                    self.misses += 1
                return self._parser._resolve(prepared, index)
            self.misses += 1
            self.text_misses += 1
        start = time.perf_counter()
        index = self._parser._index(body)
        elapsed = (time.perf_counter() - start) * 1000
        with self._lock:
            if self.max_items > 0:
                self._entries[plain] = (time.monotonic(), full, index, elapsed)
                while len(self._entries) > self.max_items:
                    self._entries.popitem(last=False)
        return self._parser._resolve(prepared, index)
