"""Exact request-boundary comparisons, not a native checkpoint implementation.

Compare Anthropic requests to Anthropic requests and translated Chat requests to
translated Chat requests separately. Only predeclared metadata identity changes
may differ. Reports contain locations/types/counts, never request content values.
External execution receipts are evidence supplied by the harness, not inferred
from conversation text; this helper cannot independently prove their truth.
"""

from __future__ import annotations

import math
import re
from typing import Mapping


_IDENTITY_POINTERS = frozenset({
    "/metadata/task_id", "/metadata/session_id", "/metadata/request_id",
    "/metadata/run_id", "/metadata/trial_id", "/metadata/attempt_id",
    "/metadata/collective_scope/run_id", "/metadata/collective_scope/trial_id",
    "/metadata/collective_scope/attempt_id",
})
_OPAQUE_ID = re.compile(r"[A-Za-z0-9_.:-]+\Z")
_SAMPLING = frozenset({
    "model", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k",
    "min_p", "seed", "stop", "stop_sequences", "thinking", "reasoning_effort",
    "chat_template_kwargs", "presence_penalty", "frequency_penalty", "repetition_penalty",
    "tool_choice", "parallel_tool_calls",
})
_MISSING = object()


def _json_object(value):
    if not isinstance(value, dict):
        raise ValueError("request must be a JSON object")
    def check(item):
        if isinstance(item, dict):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("request object keys must be strings")
            for child in item.values():
                check(child)
        elif isinstance(item, list):
            for child in item:
                check(child)
        elif type(item) not in (str, int, float, bool, type(None)):
            raise ValueError("request contains a non-JSON value")
        elif type(item) is float and not math.isfinite(item):
            raise ValueError("request contains a non-finite number")
    check(value)


def _escape(part):
    return str(part).replace("~", "~0").replace("/", "~1")


def _lookup(value, pointer):
    for part in pointer[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _category(pointer, captured, recovered):
    parts = pointer.split("/")
    root = parts[1] if len(parts) > 1 else ""
    if root == "system":
        return "system"
    if root == "messages":
        if len(parts) > 2 and parts[2].isdigit():
            index = int(parts[2])
            for body in (captured, recovered):
                messages = body.get("messages")
                if isinstance(messages, list) and index < len(messages):
                    message = messages[index]
                    if isinstance(message, dict) and message.get("role") in ("system", "developer"):
                        return "system"
        return "history"
    if root == "tools":
        return "tool_definitions"
    if root in _SAMPLING:
        return "sampling_or_budget"
    return "request_control"


def history_structure(body, protocol):
    """Count explicit protocol fields, not facts claimed in content text."""
    if protocol not in {"anthropic", "openai_chat"}:
        raise ValueError("unsupported request protocol")
    messages = body.get("messages")
    messages = messages if isinstance(messages, list) else []
    assistant = tool_calls = tool_results = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        assistant += role == "assistant"
        if protocol == "openai_chat":
            calls = message.get("tool_calls")
            tool_calls += len(calls) if role == "assistant" and isinstance(calls, list) else 0
            tool_results += role == "tool"
        elif isinstance(message.get("content"), list):
            for block in message["content"]:
                if isinstance(block, dict):
                    tool_calls += role == "assistant" and block.get("type") == "tool_use"
                    tool_results += role == "user" and block.get("type") == "tool_result"
    return {"message_count": len(messages), "assistant_messages": assistant,
            "tool_calls": tool_calls, "tool_results": tool_results,
            "prior_assistant_present": assistant > 0, "tool_result_present": tool_results > 0,
            "evidence_scope": "message_structure_only_not_environment_state"}


def compare_requests(captured, recovered, *, protocol, identity_changes=None,
                     captured_ref=None, recovered_ref=None):
    """Return exact pointer differences with optional declared opaque ID pairs.

    ``identity_changes`` maps a supported metadata JSON pointer to the exact
    ``(captured_id, recovered_id)`` pair. Missing fields and changed message/tool
    IDs cannot be excused. Capture refs identify private raw artifacts; request
    bodies are never copied into the returned report.
    """
    _json_object(captured)
    _json_object(recovered)
    if protocol not in {"anthropic", "openai_chat"}:
        raise ValueError("unsupported request protocol")
    if any(ref is not None and not isinstance(ref, str) for ref in (captured_ref, recovered_ref)):
        raise ValueError("private evidence references must be strings or null")
    if identity_changes is not None and not isinstance(identity_changes, Mapping):
        raise ValueError("identity_changes must be a mapping")
    exemptions = {}
    for pointer, pair in (identity_changes or {}).items():
        if pointer not in _IDENTITY_POINTERS:
            raise ValueError("identity exception is not an allowed metadata ID pointer")
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(value, str) or not _OPAQUE_ID.fullmatch(value) for value in pair)):
            raise ValueError("identity exception requires two explicit opaque IDs")
        if _lookup(captured, pointer) != pair[0] or _lookup(recovered, pointer) != pair[1]:
            raise ValueError("declared identity pair does not match the captured requests")
        exemptions[pointer] = pair
    differences = []
    def walk(left, right, pointer):
        if pointer in exemptions:
            return
        if left is _MISSING or right is _MISSING:
            kind = "added" if left is _MISSING else "removed"
        elif type(left) is not type(right):
            kind = "type_changed"
        elif isinstance(left, dict):
            for key in sorted(left.keys() | right.keys()):
                walk(left.get(key, _MISSING), right.get(key, _MISSING), pointer + "/" + _escape(key))
            return
        elif isinstance(left, list):
            for index in range(max(len(left), len(right))):
                walk(left[index] if index < len(left) else _MISSING,
                     right[index] if index < len(right) else _MISSING, pointer + "/" + str(index))
            return
        elif left != right:
            kind = "value_changed"
        else:
            return
        differences.append({"pointer": pointer, "kind": kind,
                            "category": _category(pointer, captured, recovered)})
    walk(captured, recovered, "")
    return {"schema_version": "fusion.qualification.request-comparison.v1", "protocol": protocol,
            "equivalent": not differences, "differences": differences,
            "declared_identity_pointers": sorted(exemptions),
            "private_evidence": {"captured_ref": captured_ref, "recovered_ref": recovered_ref},
            "captured_structure": history_structure(captured, protocol),
            "recovered_structure": history_structure(recovered, protocol),
            "environment_restoration_proven": False}


def qualify_side_effect_receipt(receipt, *, receipt_ref=None):
    """Classify externally measured prefix execution counts, never model text.

    The external harness supplies ``source_kind=external_execution_receipt``,
    ``expected_prefix_executions``, ``observed_prefix_executions`` and
    ``pending_tool_operations``. Missing/invalid evidence remains unknown.
    """
    if receipt_ref is not None and not isinstance(receipt_ref, str):
        raise ValueError("private receipt reference must be a string or null")
    keys = ("expected_prefix_executions", "observed_prefix_executions", "pending_tool_operations")
    valid = (isinstance(receipt, dict) and receipt.get("source_kind") == "external_execution_receipt"
             and all(type(receipt.get(key)) is int and receipt[key] >= 0 for key in keys))
    counts = {key: receipt[key] if valid else None for key in keys}
    status = "unknown"
    if valid:
        expected, observed, pending = (counts[key] for key in keys)
        status = ("duplicate_prefix_execution" if observed > expected else
                  "missing_prefix_execution" if observed < expected else
                  "tools_in_flight" if pending else "prefix_count_preserved")
    return {"status": status, **counts, "receipt_ref": receipt_ref,
            "source": "external_receipt" if valid else "missing_or_invalid_external_receipt",
            "independently_verified_by_helper": False}
