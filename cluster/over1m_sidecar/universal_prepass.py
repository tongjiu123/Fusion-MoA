"""Protocol-only compaction. No task or document classifiers."""
import base64
import hashlib
import json
import re
from urllib.parse import urlsplit

from .classifier import parts, validate_messages

_URI = re.compile(r"data:(image/[a-z0-9.+-]{1,80});base64,([a-z0-9+/\r\n]+(?:=[\r\n]*=?)?)",
                  re.I | re.ASCII)
_EMBEDDED = re.compile(_URI.pattern + r"""(?=$|[\s"'<>),.;\]}])""", _URI.flags)
_OBJECT = re.compile(r'\{\s*"(?:type"\s*:\s*"image(?:_url)?"|(?:source|image_url)"\s*:\s*\{)')
_BREAK = re.compile(r"\r?\n[ \t]*\r?\n")
_DECODER = json.JSONDecoder()
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_SIGNATURES = {
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/jpg": (b"\xff\xd8\xff",),
    "image/gif": (b"GIF87a", b"GIF89a"),
    "image/webp": (b"RIFF",),
    "image/bmp": (b"BM",),
}


def _data_image(mime, data):
    """Validate the declared format and bound allocations before decoding."""
    if not isinstance(mime, str) or not isinstance(data, str):
        return None, "malformed"
    mime = mime.lower()
    if mime not in _SIGNATURES:
        return None, "mime"
    data = data.replace("\r", "").replace("\n", "")
    if len(data) > 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
        return None, "size"
    if len(data) % 4 or data.endswith("==="):
        return None, "base64"
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        return None, "base64"
    if not 16 <= len(raw) <= _MAX_IMAGE_BYTES:
        return None, "size"
    if not raw.startswith(_SIGNATURES[mime]) or (mime == "image/webp" and raw[8:12] != b"WEBP"):
        return None, "magic"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}, None


def _image_block(block, *, allow_remote=True):
    if block.get("type") == "image":
        src = block.get("source")
        if isinstance(src, dict) and src.get("type") == "base64":
            return _data_image(src.get("media_type"), src.get("data"))
    elif block.get("type") == "image_url":
        image = block.get("image_url")
        url = image.get("url") if isinstance(image, dict) else image
        if isinstance(url, str):
            encoded = _URI.fullmatch(url)
            if encoded:
                return _data_image(*encoded.groups())
            if allow_remote and url[:8].lower().startswith(("http://", "https://")):
                try:
                    parsed = urlsplit(url)
                    if parsed.hostname and parsed.port != 0 and not re.search(r"[\s\x00-\x1f]", url):
                        return block, None
                except ValueError:
                    pass
    return None, "malformed"


def _images(text):
    """Recognize data URIs and stringified image/source protocol blocks.

    Invalid candidates stay verbatim. Bound JSON decoder retries on nested,
    malformed objects so adversarial prefixes can't cause quadratic scans.
    """
    offset = failures = 0
    uris = _EMBEDDED.finditer(text) if "data:" in text.lower() else iter(())
    objects = _OBJECT.finditer(text) if '"base64"' in text or '"image_url"' in text else iter(())
    uri, obj = next(uris, None), next(objects, None)
    while uri or obj:
        if obj and (not uri or obj.start() < uri.start()):
            start = obj.start()
            obj = next(objects, None)
            if start < offset or failures >= 16:
                continue
            try:
                block, end = _DECODER.raw_decode(text, start)
            except (ValueError, RecursionError):
                failures += 1
                continue
            # Never promote a valid URI prefix from inside a malformed block.
            offset = end
            image, _ = _image_block(block, allow_remote=False)
        else:
            start = uri.start()
            mime, data = uri.groups()
            data = data.rstrip("\r\n")
            end = uri.start(2) + len(data)
            uri = next(uris, None)
            if start < offset:
                continue
            offset = end
            image, _ = _data_image(mime, data)
        if image is not None:
            yield start, end, image


def _deduplicate(text, number, seen, stats):
    if len(text) < 2048:
        return text

    def block(value):
        if len(value) < 2048:
            return value
        digest = hashlib.sha256(value.encode()).hexdigest()
        if digest not in seen:
            seen[digest] = number
            return value
        stats["duplicate_blocks"] += 1
        return f"[DUPLICATE_BLOCK_REF sha256={digest} first_seen=msg#{seen[digest]}]"

    # Keep separators byte-for-byte, including CRLF and trailing blank lines.
    result: list[str] = []
    start = copied = 0
    for match in _BREAK.finditer(text):
        if match.start() - start >= 2048:
            value = text[start:match.start()]
            compact = block(value)
            if value != compact:
                result.extend((text[copied:start], compact))
                copied = match.start()
        start = match.end()
    if not start:
        return block(text)
    tail = block(text[start:])
    if result or tail != text[start:]:
        return "".join([*result, text[copied:start], tail])
    # A repeated multi-paragraph message may contain only short paragraphs.
    return block(text)


def universal_prepass(messages, image_cap=32, *, deduplicate=True):
    """Return a fresh message list, and counts without payloads or user IDs."""
    validate_messages(messages, defer_images=True)
    cap = min(32, max(0, image_cap))
    stats = dict(duplicate_blocks=0, extracted_images=0, omitted_images=0, invalid_images=0, images=0)
    seen: dict[str, dict[str, int]] = {}
    output, locations = [], []
    for number, msg in enumerate(messages, 1):
        content = msg.get("content")
        if msg["role"] in ("system", "developer") or not isinstance(content, (str, list)):
            output.append(msg)
            continue
        blocks = []
        for part in parts(content):
            if part.get("type") in ("image", "image_url"):
                image, reason = _image_block(part)
                if image is None:
                    stats["invalid_images"] += 1
                    raw = json.dumps(part, sort_keys=True, separators=(",", ":")).encode()
                    digest = hashlib.sha256(raw).hexdigest()[:16]
                    image = {"type": "text", "text": f"[INVALID_IMAGE_OMITTED sha256={digest} reason={reason}]"}
                blocks.append(image)
                continue
            if part.get("type") != "text":
                blocks.append(part)
                continue
            text = part["text"]
            start = 0

            def append_text(value):
                if deduplicate:
                    # A lower-trust block must never replace a system instruction.
                    value = _deduplicate(value, number, seen.setdefault(msg["role"], {}), stats)
                blocks.append(dict(part, text=value))

            if msg["role"] in ("tool", "user"):
                for left, right, image in _images(text):
                    if start < left:
                        append_text(text[start:left])
                    blocks.append(image)
                    stats["extracted_images"] += 1
                    start = right
            if not start or start < len(text):
                append_text(text[start:])
        for i, part in enumerate(blocks):
            if part.get("type") in ("image", "image_url"):
                locations.append((blocks, i))
        if isinstance(content, str) and len(blocks) == 1 and blocks[0]["type"] == "text":
            output.append(dict(msg, content=blocks[0]["text"]))
        else:
            output.append(dict(msg, content=blocks))

    # Preserve the newest images. Leave the text, attachment position and a
    # digest in place even when earlier pixels cannot fit the model envelope.
    stats["images"] = min(cap, len(locations))
    stats["omitted_images"] = len(locations) - stats["images"]
    for blocks, i in locations[:stats["omitted_images"]]:
        image = blocks[i]
        raw = json.dumps(image, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(raw).hexdigest()
        blocks[i] = {"type": "text", "text": f"[IMAGE_OMITTED sha256={digest} bytes={len(raw)}]"}
    return output, stats
