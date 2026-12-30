"""Structural transforms. Only the explicit image/history and non-source policies omit data."""
import base64
import binascii
import csv
import hashlib
import html
import io
import json
import re
import string
from collections import Counter

from .classifier import estimate_tokens
from .config import Over1MRescueError


def _json(obj):
    try:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError, RecursionError) as exc:
        raise Over1MRescueError("Invalid JSON value") from exc


def _unique_keys(pairs):
    entry = dict(pairs)
    if len(entry) != len(pairs):
        raise Over1MRescueError("Duplicate JSON key")
    return entry


def _ids(items):
    if not isinstance(items, list) or not items:
        raise Over1MRescueError("Expected a non-empty array")
    if any(not isinstance(i, dict) or type(i.get("id")) not in (str, int) for i in items):
        raise Over1MRescueError("Missing or invalid item ID")
    ids = [i["id"] for i in items]
    if len(set(ids)) != len(ids):
        raise Over1MRescueError("Duplicate item ID")
    return ids


def parse_s1(text):
    """Find the trailing array, ignoring example arrays inside the wrapper."""
    if text.rstrip().endswith("]"):
        decoder = json.JSONDecoder(object_pairs_hook=_unique_keys)
        for candidate in re.finditer(r"\[\s*\{", text):
            try:
                items, end = decoder.raw_decode(text, candidate.start())
            except (ValueError, RecursionError):
                continue
            if not text[end:].strip():
                _ids(items)
                if any(not isinstance(i.get("prompt"), str) for i in items):
                    raise Over1MRescueError("Missing batch item prompt")
                return text[:candidate.start()], items
    raise Over1MRescueError("Missing or invalid trailing judge array")


def _shared_context(item):
    prompt = item["prompt"]
    key = []
    for tag in ("TASK_PROMPT", "CONTESTANT_RESPONSE"):
        start = prompt.find(f"<{tag}>")
        stop = prompt.find(f"</{tag}>", start)
        if start < 0 or stop < 0:
            return None
        key.append(hashlib.sha256(prompt[start:stop].encode()).digest())
    return tuple(key)


def split_s1_json_batch(text, target_subbatch_tokens=200_000):
    """Return wrapped sub-prompts and original IDs. Equal contexts stay adjacent."""
    prefix, items = parse_s1(text)
    groups: dict = {}
    for item in items:
        groups.setdefault(_shared_context(item), []).append(item)
    overhead = estimate_tokens(prefix + "[]")
    batches = []
    for group in groups.values():
        current: list[str] = []
        size = overhead
        for item in group:
            encoded = _json(item)
            cost = estimate_tokens(encoded)
            if overhead + cost > target_subbatch_tokens:
                raise Over1MRescueError("Single judge item exceeds sub-batch budget")
            if size + cost + bool(current) > target_subbatch_tokens:
                batches.append(prefix + "[" + ",".join(current) + "]")
                current, size = [], overhead
            size += cost + bool(current)
            current.append(encoded)
        batches.append(prefix + "[" + ",".join(current) + "]")
    return batches, [i["id"] for i in items]


def stitch_s1_json_responses(responses, original_ids):
    """Validate all worker results before releasing a single byte of output."""
    ordered = list(original_ids)
    _ids([{"id": key} for key in ordered])
    results = {}
    for response in responses:
        if not isinstance(response, str):
            raise Over1MRescueError("Invalid judge response")
        fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", response, re.S | re.I)
        try:
            items = json.loads(fenced[1] if fenced else response, object_pairs_hook=_unique_keys)
        except (ValueError, RecursionError) as exc:
            raise Over1MRescueError("Invalid judge JSON") from exc
        for key, item in zip(_ids(items), items):
            if key in results:
                raise Over1MRescueError("Duplicate result ID")
            results[key] = item
    if results.keys() != set(ordered):
        raise Over1MRescueError("Missing or unexpected result ID")
    return _json([results[key] for key in ordered])


_URI = r"data:(image/[a-z0-9.+-]+);base64,([a-z0-9+/=]*)"
_IMAGE = re.compile(_URI + r'|\{\s*"(?:type"\s*:\s*"image"|source"\s*:\s*\{)', re.I)
_DECODER = json.JSONDecoder()


def _tool_images(text):
    offset = 0
    while match := _IMAGE.search(text, offset):
        offset = match.end()
        mime, data = match.groups()
        if mime is None:
            try:
                obj, end = _DECODER.raw_decode(text, match.start())
            except (ValueError, RecursionError):
                continue
            source = obj.get("source")
            if (obj.get("type") != "image" or not isinstance(source, dict)
                    or source.get("type") != "base64"):
                continue
            offset = end
            mime, data = source.get("media_type"), source.get("data")
        if (not isinstance(mime, str) or not re.fullmatch(r"image/[a-z0-9.+-]+", mime, re.I)
                or not isinstance(data, str) or not data):
            raise Over1MRescueError("Invalid tool image")
        try:
            pixels = base64.b64decode(data, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise Over1MRescueError("Invalid tool image encoding") from exc
        if not pixels:
            raise Over1MRescueError("Empty tool image")
        yield match.start(), offset, mime, data, pixels


def repair_s3_b64_in_tool(messages, max_recent_images=8):
    """Process from newest to oldest. Preserve tool IDs, non-image text and existing parts."""
    result = list(messages)
    remaining = max_recent_images
    for i in reversed(range(len(messages))):
        msg = messages[i]
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not isinstance(parts, list):
            continue
        out, changed = [], False
        for part in reversed(parts):
            if not isinstance(part, dict) or part.get("type") != "text":
                out.append(part)
                continue
            text = part["text"]
            matches = list(_tool_images(text))
            if not matches:
                out.append(part)
                continue
            changed = True
            cursor = len(text)
            for start, end, mime, data, pixels in reversed(matches):
                if cursor > end:
                    out.append(dict(part, text=text[end:cursor]))
                if remaining > 0:
                    remaining -= 1
                    url = f"data:{mime};base64,{data}"
                    out.append({"type": "image_url", "image_url": {"url": url}})
                else:
                    digest = hashlib.sha256(pixels).hexdigest()
                    marker = (f"[historical tool image omitted: mime={mime}, "
                              f"bytes={len(pixels)}, sha256={digest}]")
                    out.append(dict(part, text=marker))
                cursor = start
            if cursor:
                out.append(dict(part, text=text[:cursor]))
        if changed:
            result[i] = dict(msg, content=out[::-1])
    return result


_TR = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)
_CELL = re.compile(r"<t([dh])\b[^>]*>(.*?)</t\1\s*>", re.I | re.S)
_BREAK = re.compile(r"<br\s*/?>", re.I)
_TAG = re.compile(r"<[^>]*>")


def _html_rows(source, include_headers=True):
    """Each source cell appears once, including empty cells and embedded line breaks."""
    for row in _TR.finditer(source):
        cells = _CELL.findall(row[1])
        if not cells or (not include_headers and all(tag.lower() == "h" for tag, _ in cells)):
            continue
        yield [html.unescape(_TAG.sub("", _BREAK.sub("\n", s)) if "<" in s else s)
               for _, s in cells]


def _as_list(value):
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    return value if isinstance(value, list) else None


def _cell_legend(groups):
    """Replace only repeated non-numeric labels and dash runs, never amounts."""
    counts: Counter[str] = Counter()
    for _, tables in groups:
        for table in tables:
            if table.get("table_row_columns"):
                counts.update(re.findall(r"<td[^>]*>([^<>]+)</td>", table.get("table_content") or ""))
    aliases = (f"~{c}" for c in string.ascii_letters if f"~{c}" not in counts)
    candidates = (s for s, n in counts.items()
                  if n >= 20 and len(s) > 4 and not re.search(r"[0-9&]", s))
    ranked = sorted(candidates, key=lambda s: counts[s] * (len(s) - 2), reverse=True)
    return dict(zip(ranked, aliases))


def _write_table(table, output, registry, copies, legend):
    rows = _as_list(table.get("table_rows"))
    source = table.get("table_content")
    projection = _as_list(table.get("table_row_columns"))
    metadata = {}
    for key, value in table.items():
        if key in ("table_rows", "table_content"):
            continue
        if isinstance(value, str) and len(value) >= 80:
            if value not in registry:
                registry[value] = f"@{len(registry)}"
                output.write(registry[value] + "=" + _json(value) + "\n")
            value = registry[value]
        metadata[key] = value
    if legend:
        unique = {key: metadata.pop(key) for key in ("idx", "table_row_count") if key in metadata}
        fixed = _json(metadata)
        if fixed not in registry:
            registry[fixed] = f"M{len(registry)}"
            output.write(registry[fixed] + "=" + fixed + "\n")
        metadata = {"meta": registry[fixed], **unique}
    if source and projection:
        key = (source, _json(rows), _json(projection))
        if key in copies:
            output.write(_json(metadata) + f" same rows as {copies[key]}\n")
            return
        copies[key] = f"T{len(copies)}"
        output.write(copies[key] + " ")
    output.write(_json(metadata) + "\n")
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    if not rows:
        if source:
            rows = list(_html_rows(source))
            if not rows:
                raise Over1MRescueError("No readable cells in HTML table")
        elif rows is None:
            raise Over1MRescueError("Table has no readable rows")
    elif source and projection:
        # Some real files only expose a projection in table_rows. Recover the
        # other columns, including amounts, without repeating matching cells.
        full = list(_html_rows(source, include_headers=False))
        if full:
            if legend:
                writer.writerows([legend.get(c, c) for c in row] for row in full)
            else:
                writer.writerows(full)
            overrides = {}
            for n, row in enumerate(rows):
                cells = row if isinstance(row, list) else [row]
                if (n >= len(full) or any(type(j) is not int or j < 0 for j in projection)
                        or cells != [full[n][j].replace("\n", "") if j < len(full[n]) else ""
                                     for j in projection]):
                    overrides[n] = row
            if overrides:
                output.write("Projected table_rows overrides (0-based): " + _json(overrides) + "\n")
            return
    for row in rows:
        cells = row if isinstance(row, list) else [row]
        writer.writerow(c if isinstance(c, str) else _json(c) for c in cells)


def compact_s4_multi_table(text):
    """Keep prompt boundaries and group keys. Intern repeated long metadata verbatim."""
    marker = re.search(r"\*\*Tables\*\*\s*", text)
    if not marker:
        raise Over1MRescueError("Missing Tables section")
    try:
        body, end = _DECODER.raw_decode(text, marker.end())
        output = io.StringIO()
        output.write(text[:marker.end()] + "TSV; @N references prior metadata definitions\n")
        if isinstance(body, dict) and "tables" in body:
            tables = body.pop("tables")
            output.write(_json(body) + "\n")
        else:
            tables = body
        groups = tables.items() if isinstance(tables, dict) else [(None, tables)]
        output.write("Tn rows are full TSV. For table_rows project table_row_columns "
                     "(0-based), pad missing cells with blanks, remove embedded newlines, "
                     "then apply row overrides.\n")
        registry: dict = {}
        copies: dict = {}
        legend = _cell_legend(groups) if end - marker.end() > 7_000_000 else {}
        if legend:
            output.write("TSV cell aliases and Mn shared metadata\n")
            output.write(_json({v: k for k, v in legend.items()}) + "\n")
        for year, entries in groups:
            if year is not None:
                output.write("[group " + _json(year) + "]\n")
            for table in entries:
                _write_table(table, output, registry, copies, legend)
        output.write(text[end:])
        return output.getvalue()
    except (ValueError, AttributeError, TypeError, RecursionError) as exc:
        raise Over1MRescueError("Invalid Tables section") from exc


_FILE = re.compile(r"(?m)^## ([^\n]+)")
_BINARY = re.compile(
    r"\.(?:mkv|mp4|webm|avi|mov|mp3|wav|ogg|flac|png|jpe?g|gif|webp|ico|bmp|tiff?|pdf|"
    r"zip|tar|gz|7z|rar|woff2?|ttf|eot|otf|wasm|bin|exe|dll|so|dylib|pyc|class|jar|psd|"
    r"ai|sketch|glb|gltf|fbx|obj|sqlite|db)$", re.I)
_GENERATED = re.compile(
    r"(?:^|/)(?:(?:vendor|node_modules|dist|build|refs)/|(?:package-lock\.json|"
    r"pnpm-lock\.yaml|npm-shrinkwrap\.json|[^/]+\.lock)$)|\.min\.(?:js|css)$|\.map$", re.I)
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_INLINE = re.compile(_URI, re.I)


def _omit_reason(path, body):
    if _BINARY.search(path):
        return "binary extension"
    if _GENERATED.search(path.replace("\\", "/")):
        return "vendor/generated"
    sample = body[:8000]
    if len(_CONTROLS.findall(sample)) > len(sample) * 0.02:
        return "binary controls"
    if len(body) > 30_000 and len(body) > 500 * max(1, body.count("\n")):
        return "minified"
    return None


def clean_s5_code_review(text):
    """Strip embedded images before testing line length so surrounding code survives."""
    matches = list(_FILE.finditer(text))
    if not matches:
        return _INLINE.sub("[base64 image omitted]", text)
    out = [_INLINE.sub("[base64 image omitted]", text[:matches[0].start()])]
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        path = match[1].strip()
        original = text[match.end():end]
        body = _INLINE.sub("[base64 image omitted]", original)
        reason = _omit_reason(path, body)
        if reason:
            size = len(original.encode("utf-8"))
            out.append(f"[omitted non-source file: {path}, bytes={size}, reason={reason}]\n")
        else:
            out.extend((match[0], body))
    return "".join(out)
