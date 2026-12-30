"""Local protocol adapters. Never forward caller headers to the model endpoint."""
import json
import time
import uuid

from .classifier import MAX_BLOCKS, MAX_MESSAGES
from .config import Over1MRescueError
from .validation import parse_json


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def openai_request(body):
    """Translate Anthropic text, image, tool_use, and tool_result blocks."""
    try:
        return _translate(body)
    except Over1MRescueError:
        raise
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError) as exc:
        raise Over1MRescueError("Invalid Anthropic request") from exc


def _translate(body):
    messages = []
    if not isinstance(body.get("messages"), list) or not 1 <= len(body["messages"]) <= MAX_MESSAGES:
        raise Over1MRescueError("Expected Anthropic messages")
    blocks = 0
    if "system" in body:
        system = body["system"]
        if not isinstance(system, str):
            if (not isinstance(system, list) or not 1 <= len(system) <= MAX_BLOCKS
                    or any(p["type"] != "text" or not isinstance(p["text"], str) for p in system)):
                raise Over1MRescueError("Unsupported system block")
            blocks = len(system)
        messages.append({"role": "system", "content": system})
    for message in body["messages"]:
        role, content = message["role"], message["content"]
        if role not in ("user", "assistant"):
            raise Over1MRescueError("Unsupported Anthropic role")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list) or not content:
            raise Over1MRescueError("Expected Anthropic content blocks")
        blocks += len(content)
        if blocks > MAX_BLOCKS:
            raise Over1MRescueError("Too many Anthropic content blocks")
        parts: list[dict] = []
        calls = []
        for p in content:
            if p["type"] == "tool_result":
                if (role != "user" or parts or not isinstance(p["tool_use_id"], str)
                        or not p["tool_use_id"] or not isinstance(p.get("is_error", False), bool)):
                    raise Over1MRescueError("Invalid Anthropic tool result")
                if isinstance(p.get("content"), list):
                    blocks += len(p["content"])
                    if blocks > MAX_BLOCKS:
                        raise Over1MRescueError("Too many Anthropic content blocks")
                output = _parts(p.get("content", ""))
                if p.get("is_error"):
                    marker = "[tool_result is_error=true]"
                    output = (marker + "\n" + output if isinstance(output, str) else
                              [{"type": "text", "text": marker}, *output])
                messages.append({"role": "tool", "tool_call_id": p["tool_use_id"], "content": output})
            elif p["type"] == "tool_use":
                if (role != "assistant" or not isinstance(p["input"], dict)
                        or not all(isinstance(p[k], str) and p[k] for k in ("id", "name"))):
                    raise Over1MRescueError("Invalid Anthropic tool use")
                calls.append({"id": p["id"], "type": "function", "function": {
                    "name": p["name"], "arguments": dumps(p["input"])}})
            else:
                parts.extend(_parts([p]))
        if parts or calls:
            m = {"role": role, "content": parts or None}
            if calls:
                m["tool_calls"] = calls
            messages.append(m)
    result = dict(body, messages=messages)
    if body.get("tools"):
        result["tools"] = [{"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""),
            "parameters": t["input_schema"]}} for t in body["tools"]]
    choice = body.get("tool_choice")
    if isinstance(choice, dict):
        kind = choice["type"]
        if kind == "tool":
            result["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        else:
            result["tool_choice"] = {"auto": "auto", "any": "required", "none": "none"}[kind]
        if "disable_parallel_tool_use" in choice:
            result["parallel_tool_calls"] = not choice["disable_parallel_tool_use"]
    if body.get("stop_sequences"):
        result["stop"] = body["stop_sequences"]
    return result


def _parts(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise Over1MRescueError("Invalid content")
    result: list[dict] = []
    for block in content:
        if block["type"] == "text" and isinstance(block["text"], str):
            result.append({"type": "text", "text": block["text"]})
        elif block["type"] == "image":
            src = block.get("source")
            if (isinstance(src, dict) and src.get("type") == "base64"
                    and isinstance(src.get("media_type"), str) and isinstance(src.get("data"), str)):
                url = "data:" + src["media_type"] + ";base64," + src["data"]
                result.append({"type": "image_url", "image_url": {"url": url}})
            else:
                # Let the universal prepass replace bad input in place, preserving tool IDs.
                result.append(block)
        else:
            raise Over1MRescueError("Unsupported input block")
    return result


def completion(model, message, usage, anthropic=False, finish="stop", stop_sequence=None):
    uid = uuid.uuid4().hex
    calls = message.get("tool_calls") or []
    if anthropic:
        blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
        for c in calls:
            blocks.append({"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                           "input": parse_json(c["function"]["arguments"])})
        if stop_sequence is None:
            stop_sequence = message.get("stop_sequence")
        if not isinstance(stop_sequence, str):  # A vLLM stop token ID is not a matched string.
            stop_sequence = None
        if finish == "length":
            stop = "max_tokens"
        elif calls:
            stop = "tool_use"
        else:
            stop = "stop_sequence" if stop_sequence is not None else "end_turn"
        return dict(id="msg_" + uid, type="message", role="assistant", content=blocks, model=model,
                    stop_reason=stop, stop_sequence=stop_sequence if stop == "stop_sequence" else None,
                    usage=dict(input_tokens=usage["prompt_tokens"],
                               output_tokens=usage["completion_tokens"]))
    if calls and finish != "length":
        finish = "tool_calls"
    return dict(id="chatcmpl-" + uid, object="chat.completion", created=int(time.time()), model=model,
                choices=[dict(index=0, message=message, finish_reason=finish)],
                usage=usage)


def events(response, anthropic=False):
    if not anthropic:
        choice = response["choices"][0]
        base = dict(response, object="chat.completion.chunk")
        usage = base.pop("usage")
        msg = dict(choice["message"])
        if msg.get("tool_calls"):
            msg["tool_calls"] = [dict(c, index=i) for i, c in enumerate(msg["tool_calls"])]
        for delta, reason in [(msg, None), ({}, choice["finish_reason"])]:
            yield "data: " + dumps(dict(base, choices=[dict(index=0, delta=delta, finish_reason=reason)])) + "\n\n"
        yield "data: " + dumps(dict(base, choices=[], usage=usage)) + "\n\n"
        yield "data: [DONE]\n\n"
        return

    def event(name, **data):
        return f"event: {name}\ndata: {dumps(dict(data, type=name))}\n\n"

    yield event("message_start", message=dict(response, content=[], stop_reason=None, stop_sequence=None,
                usage=dict(response["usage"], output_tokens=0)))
    for i, block in enumerate(response["content"]):
        if block["type"] == "text":
            start = dict(block, text="")
            delta = dict(type="text_delta", text=block["text"])
        else:
            start = dict(block, input={})
            delta = dict(type="input_json_delta", partial_json=dumps(block["input"]))
        yield event("content_block_start", index=i, content_block=start)
        yield event("content_block_delta", index=i, delta=delta)
        yield event("content_block_stop", index=i)
    yield event("message_delta",
                delta=dict(stop_reason=response["stop_reason"], stop_sequence=response["stop_sequence"]),
                usage=dict(output_tokens=response["usage"]["output_tokens"]))
    yield event("message_stop")
