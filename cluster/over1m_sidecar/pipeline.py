"""Shared request planning for both live execution and the offline benchmark."""
from dataclasses import dataclass

from .classifier import estimate_messages, parts
from .config import Over1MRescueError
from .tier1_lossless import (clean_s5_code_review, compact_s4_multi_table,
                             parse_s1, repair_s3_b64_in_tool, split_s1_json_batch,
                             stitch_s1_json_responses)
from .tier3_overflow_masking import compact_s7_citation_eval, compact_s8_agent_loop


@dataclass
class Transform:
    jobs: list
    original_ids: list | None = None
    batch_ids: list | None = None

    def combine(self, answers):
        if not self.original_ids:
            return answers[0]
        if not self.batch_ids or len(answers) != len(self.batch_ids):
            raise Over1MRescueError("Missing judge response")
        validated = [stitch_s1_json_responses([a], ids) for a, ids in zip(answers, self.batch_ids)]
        return stitch_s1_json_responses(validated, self.original_ids)


def _text_target(messages):
    for i in reversed(range(len(messages))):
        if messages[i]["role"] != "user":
            continue
        content = messages[i]["content"]
        if isinstance(content, str):
            return i, None, content
        candidates = [(j, p["text"]) for j, p in enumerate(content) if p.get("type") == "text"]
        if candidates:
            j, text = max(candidates, key=lambda pair: len(pair[1]))
            return i, j, text
    raise Over1MRescueError("No user prompt")


def transform(messages, subtype, target=850000):
    code = subtype[:2]
    if code == "S3":
        return Transform([repair_s3_b64_in_tool(messages)])
    if code == "S8":
        return Transform([compact_s8_agent_loop(messages, target_tokens=target - 1)])
    i, j, text = _text_target(messages)

    def replace(value):
        content = value
        if j is not None:
            content = messages[i]["content"].copy()
            content[j] = dict(content[j], text=value)
        result = messages.copy()
        result[i] = dict(messages[i], content=content)
        return result

    if code == "S1":
        batches, ids = split_s1_json_batch(text, min(200000, target - estimate_messages(replace("")) - 1))
        batch_ids = [[item["id"] for item in parse_s1(batch)[1]] for batch in batches]
        return Transform([replace(batch) for batch in batches], ids, batch_ids)
    if code == "S7":
        compact = compact_s7_citation_eval(text, target_tokens=target - estimate_messages(replace("")) - 1)
    elif code == "S4":
        compact = compact_s4_multi_table(text)
    elif code == "S5":
        compact = clean_s5_code_review(text)
    else:
        raise Over1MRescueError("No structural transform")
    return Transform([replace(compact)])


def cost(messages):
    images = sum(p.get("type") in ("image", "image_url")
                 for m in messages for p in parts(m.get("content")))
    if images > 32:
        raise Over1MRescueError("Image limit exceeded")
    return estimate_messages(messages)
