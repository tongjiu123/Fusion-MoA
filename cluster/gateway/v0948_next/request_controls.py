"""Public request controls owned by the Fusion-MOA Gateway."""

from __future__ import annotations

from typing import Any, Mapping


MOA_REQUEST_MODES = frozenset({"auto", "panel_once", "always", "initial_panel"})
DEFAULT_REASONING_EFFORT = "medium"

# Normalize OpenAI / Kimi effort aliases and preserve the caller's high setting.
REASONING_EFFORT_ALIASES = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
_THINKING_OFF_EFFORTS = frozenset({"none", "off", "false", "0"})
ALLOWED_TOOLS_MODES = frozenset({"auto", "required"})


def _reasoning_effort_is_off(value: Any) -> bool:
    return str(value or "").strip().lower() in _THINKING_OFF_EFFORTS


def request_uses_thinking(body: Mapping[str, Any]) -> bool:
    if body.get("enable_thinking") is False or _reasoning_effort_is_off(body.get("reasoning_effort")):
        return False
    chat_kwargs = body.get("chat_template_kwargs")
    return not (
        isinstance(chat_kwargs, Mapping)
        and (chat_kwargs.get("enable_thinking") is False
             or _reasoning_effort_is_off(chat_kwargs.get("reasoning_effort")))
    )


def _map_reasoning_effort(value: Any, field: str) -> Any:
    if value is None:
        return None
    if _reasoning_effort_is_off(value):
        return "none"
    mapped = REASONING_EFFORT_ALIASES.get(value.strip().lower()) if isinstance(value, str) else None
    if mapped is None:
        allowed = ", ".join(sorted({*REASONING_EFFORT_ALIASES, *_THINKING_OFF_EFFORTS}))
        raise ValueError(f"{field} must be one of: {allowed}")
    return mapped


def _tool_name(tool: Any) -> str | None:
    if not isinstance(tool, Mapping):
        return None
    function = tool.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
    else:
        name = tool.get("name")
    return name if isinstance(name, str) and name else None


def _apply_allowed_tools(normalized: dict[str, Any]) -> None:
    """Rewrite tool_choice={"type": "allowed_tools", ...} for vLLM.

    vLLM only knows none/auto/required/named. Both the Chat Completions form
    ({"type": "allowed_tools", "allowed_tools": {"mode", "tools"}}) and the flat
    form ({"type": "allowed_tools", "mode", "tools"}) become the subset of
    `tools` they name, with tool_choice set to the given mode.
    """

    choice = normalized.get("tool_choice")
    if not isinstance(choice, Mapping) or choice.get("type") != "allowed_tools":
        return
    spec = choice.get("allowed_tools")
    if not isinstance(spec, Mapping):
        spec = choice
    mode = spec.get("mode", "auto")
    if not isinstance(mode, str) or mode not in ALLOWED_TOOLS_MODES:
        raise ValueError("tool_choice.allowed_tools mode must be auto or required")
    entries = spec.get("tools")
    if not isinstance(entries, list) or not entries:
        raise ValueError("tool_choice.allowed_tools must list at least one tool")
    names: list[str] = []
    for entry in entries:
        name = _tool_name(entry)
        if name is None or (isinstance(entry, Mapping) and entry.get("type", "function") != "function"):
            raise ValueError("tool_choice.allowed_tools entries must be function tools with a name")
        names.append(name)
    tools = normalized.get("tools")
    if not isinstance(tools, list) or not tools:
        raise ValueError("tool_choice.allowed_tools requires a non-empty tools array")
    declared = {_tool_name(tool) for tool in tools}
    missing = sorted(set(names) - declared)
    if missing:
        raise ValueError("tool_choice.allowed_tools names tools not in tools: " + ", ".join(missing))
    allowed = set(names)
    normalized["tools"] = [tool for tool in tools if _tool_name(tool) in allowed]
    normalized["tool_choice"] = mode


def normalize_request_body(
    body: Mapping[str, Any], *, default_mode: str = "auto"
) -> dict[str, Any]:
    """Normalize top-level MoA controls into internal request metadata."""

    normalized = dict(body)
    metadata_raw = body.get("metadata")
    metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}

    metadata_moa = metadata.get("moa")
    if metadata_moa is not None and not isinstance(metadata_moa, Mapping):
        raise ValueError("metadata.moa must be a JSON object")
    top_level_moa = body.get("moa")
    if "moa" in body and not isinstance(top_level_moa, Mapping):
        raise ValueError("moa must be a JSON object")

    moa: dict[str, Any] = {}
    if isinstance(metadata_moa, Mapping):
        moa.update(metadata_moa)
    if isinstance(top_level_moa, Mapping):
        moa.update(top_level_moa)

    mode = moa.get("mode", default_mode)
    if not isinstance(mode, str) or mode not in MOA_REQUEST_MODES:
        allowed = ", ".join(sorted(MOA_REQUEST_MODES))
        raise ValueError(f"moa.mode must be one of: {allowed}")
    if moa or default_mode != "auto":
        moa["mode"] = mode
        metadata["moa"] = moa

    normalized["metadata"] = metadata
    normalized.pop("moa", None)
    _apply_allowed_tools(normalized)
    top_level_effort = None
    if "reasoning_effort" in normalized:
        top_level_effort = _map_reasoning_effort(normalized["reasoning_effort"], "reasoning_effort")
        normalized["reasoning_effort"] = top_level_effort
    thinking_disabled = not request_uses_thinking(normalized)
    chat_kwargs_raw = normalized.get("chat_template_kwargs")
    if isinstance(chat_kwargs_raw, Mapping):
        chat_kwargs: dict[str, Any] = dict(chat_kwargs_raw)
    elif chat_kwargs_raw is None or thinking_disabled:
        chat_kwargs = {}
    else:
        return normalized
    if thinking_disabled:
        chat_kwargs["enable_thinking"] = False
    # vLLM lets a top-level reasoning_effort override chat_template_kwargs; keep
    # both equal so the Gateway's own reads agree with what D12 renders.
    if top_level_effort is not None and top_level_effort != "none":
        chat_kwargs["reasoning_effort"] = top_level_effort
    elif "reasoning_effort" in chat_kwargs:
        value = chat_kwargs["reasoning_effort"]
        if top_level_effort is None and chat_kwargs.get("enable_thinking") is not False:
            # D12 renders this value, so an unknown one is a clean 400 here.
            chat_kwargs["reasoning_effort"] = _map_reasoning_effort(
                value, "chat_template_kwargs.reasoning_effort")
        elif isinstance(value, str):
            # Thinking off or overridden: D12 never reads it, so do not reject it.
            chat_kwargs["reasoning_effort"] = REASONING_EFFORT_ALIASES.get(value, value)
    if chat_kwargs.get("enable_thinking") is not False:
        chat_kwargs.setdefault("reasoning_effort", DEFAULT_REASONING_EFFORT)
    normalized["chat_template_kwargs"] = chat_kwargs
    return normalized


__all__ = [
    "ALLOWED_TOOLS_MODES",
    "DEFAULT_REASONING_EFFORT",
    "MOA_REQUEST_MODES",
    "REASONING_EFFORT_ALIASES",
    "normalize_request_body",
    "request_uses_thinking",
]
