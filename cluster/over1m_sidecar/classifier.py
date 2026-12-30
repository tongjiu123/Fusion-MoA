"""Bounded prefix routing, independent of full input token estimation."""
import json
import re

from .config import Over1MRescueError

MAX_MESSAGES = 8192
MAX_BLOCKS = 65536

NATIVE = "T0_native_fit"
CONTEXT = 1_048_576
PATTERNS = {
    "Judge each item in the JSON array independently": "S1_json_batch_judge",
    "grading a submitted deliverable against one binary rubric check": "S2a_deliverable_1rubric_mm",
    "grading one submitted deliverable against multiple binary rubric checks": "S2b_deliverable_multi_rubric",
    "Compare two submitted deliverables against all supplied pairwise rubric": "S2c_deliverable_pairwise",
    "Claude Agent SDK": "S3_claude_agent_b64_in_tool",
    "synthesize question-answering data based on the multiple tables provided": "S4_multi_table_qa_synth",
    "代码审查专家": "S5_cn_code_review",
    "expert evaluator assessing a submission against specific quality criteria": "S6_en_submission_eval_csv_xlsx",
    "引用质量评估员": "S7_cn_citation_eval",
}


_DENSE_ASCII = bytes(range(32)) + b"0123456789\x7f"


def estimate_tokens(text, images=0):
    """One per control, digit or non-ASCII code point. Other ASCII costs 1/3.2."""
    raw = text.encode("ascii", "replace")
    special = len(raw) - len(raw.translate(None, _DENSE_ASCII))
    if not text.isascii():
        special += raw.count(b"?") - text.count("?")
    return special + ((len(raw) - special) * 5 + 15) // 16 + images * 1000


def validate_messages(messages, *, defer_images=False):
    """Fail before any normalization can silently drop invalid messages or blocks."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise Over1MRescueError("Invalid message count")
    blocks = 0
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in (
                "system", "developer", "user", "assistant", "tool"):
            raise Over1MRescueError("Invalid message role")
        role = msg["role"]
        if role == "tool" and (not isinstance(msg.get("tool_call_id"), str)
                               or not msg["tool_call_id"].strip()):
            raise Over1MRescueError("Missing tool result ID")
        calls = msg.get("tool_calls")
        if calls is not None:
            if role != "assistant" or not isinstance(calls, list) or len(calls) > 128:
                raise Over1MRescueError("Invalid message tool calls")
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                if (not isinstance(fn, dict) or call.get("type") != "function"
                        or not isinstance(call.get("id"), str) or not call["id"].strip()
                        or not isinstance(fn.get("name"), str) or not fn["name"].strip()
                        or not isinstance(fn.get("arguments"), str)):
                    raise Over1MRescueError("Invalid historical tool call")
        content = msg.get("content")
        if content is None and calls:
            continue
        if isinstance(content, str):
            if not content and not calls and role != "tool":
                raise Over1MRescueError("Empty message content")
            continue
        if not isinstance(content, list) or (not content and not calls):
            raise Over1MRescueError("Invalid message content")
        blocks += len(content)
        if blocks > MAX_BLOCKS:
            raise Over1MRescueError("Too many content blocks")
        for block in content:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind in ("text", "input_text", "output_text"):
                if not isinstance(block.get("text"), str):
                    raise Over1MRescueError("Invalid text block")
            elif defer_images and kind in ("image", "image_url") and role in ("user", "tool"):
                # Universal prepass redacts malformed attachments before model input.
                continue
            elif kind == "image_url" and role in ("user", "tool"):
                image = block.get("image_url")
                url = image.get("url") if isinstance(image, dict) else image
                if not isinstance(url, str) or not url:
                    raise Over1MRescueError("Invalid image URL")
            elif kind == "image" and role in ("user", "tool"):
                source = block.get("source")
                if (not isinstance(source, dict) or source.get("type") != "base64"
                        or not isinstance(source.get("data"), str) or not source["data"]):
                    raise Over1MRescueError("Invalid image block")
            else:
                raise Over1MRescueError("Unsupported message block")


def parts(content):
    if isinstance(content, str):
        yield {"type": "text", "text": content}
    elif isinstance(content, list):
        yield from (p for p in content if isinstance(p, dict))


def estimate_messages(messages):
    total = 3
    for m in messages:
        total += 5
        for p in parts(m.get("content")):
            if p.get("type") in ("image", "image_url"):
                total += 1000
            elif p.get("type") == "text":
                total += estimate_tokens(p.get("text") or "")
            else:
                total += estimate_tokens(json.dumps(p, ensure_ascii=False))
        if m.get("tool_calls"):
            total += estimate_tokens(json.dumps(m["tool_calls"], ensure_ascii=False))
    return total


def _prefix(content):
    head = ""
    for p in parts(content):
        head += (p.get("text") or "")[:1024]
        if len(head) >= 1024:
            break
    return head[:1024]


def classify_request(body, original_tokens=None):
    """Supply trusted preflight/index counts to distinguish native fit."""
    if original_tokens is not None and original_tokens <= CONTEXT:
        return NATIVE
    messages = body.get("messages", [])
    heads = {"system": _prefix(body.get("system"))}
    encoded = False
    for m in messages:
        role = m.get("role")
        if role in ("system", "user") and not heads.get(role):
            heads[role] = _prefix(m.get("content"))
        elif role == "tool" and not encoded:
            text = _prefix(m.get("content"))
            encoded = "data:image/" in text or bool(re.search(r'"image".{0,180}"base64"', text, re.S))
    head = " ".join(heads.values())
    for marker, subtype in PATTERNS.items():
        if marker in head:
            return subtype
    if encoded:
        return PATTERNS["Claude Agent SDK"]
    if len(messages) >= 10:
        return "S8_true_multiturn_agent_loop"
    return "S9_other_deliverable_or_doc"


def tier_for(subtype):
    return {"T0": "T0", "S1": "T1", "S3": "T1", "S4": "T1", "S5": "T1",
            "S7": "T3", "S8": "T3"}.get(subtype[:2], "T2")
