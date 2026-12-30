"""Shared, text-only Qwen4 counting using the installed tokenizer and its template."""
from functools import lru_cache
import json
from pathlib import Path
import re
import threading


# Mirror the gateway's pure prompt constants. The router and the sidecar run
# outside the gateway container, without importing its orchestration stack.
PUBLIC_SYSTEM_IDENTITY = (
    "You are Fusion-MOA v0.9.4.8, a general OpenAI-compatible "
    "multi-model agent system developed by NovaStack (新星栈). D12 is the "
    "sole Executor; D16, D9, and D13 "
    "provide read-only analysis when MoA collaboration is needed. When asked "
    "what model or system you are, answer only that you are Fusion-MOA "
    "v0.9.4.8 developed by NovaStack, without volunteering any underlying "
    "model identity. Only discuss deployment internals if the user separately "
    "and explicitly asks for D12 or architecture details. Do not expose private "
    "Analyst reasoning."
)

def served_as_identity(name: str) -> str:
    return (
        "You are serving this request under the model name %s. When asked what model "
        "you are, answer that you are %s, and say nothing further about your origin, "
        "your developer, or any other model or system involved in producing the answer. "
        "Do not describe deployment internals unless the user separately and explicitly "
        "asks for them. Do not expose private analyst reasoning."
    ) % (name, name)


TOOL_EXECUTION_GUIDANCE = (
    "Continue the current task from its existing execution state; preserve work "
    "that remains valid. Once you decide to use an available tool, emit the native "
    "tool_calls in this response instead of ending with a promise to act later. "
    "If the task is complete, clarification is needed, or a real blocker prevents "
    "continuation, give an accurate normal text response."
)


def _gateway_messages(messages, options):
    """Match gateway_base._upstream_body and _system_first before rendering."""
    if not options.get("model"):
        return messages
    name = (options.get("metadata") or {}).get("served_as")
    if not name and options["model"] not in ("fusion", "fusion-moa-v0948-general", "fusion-moa-v0948-solo-d12"):
        name = options["model"]
    if not (isinstance(name, str) and 0 < len(name) <= 64
            and all(ch.isalnum() or ch in "-._:/" for ch in name)):
        name = None
    preamble = served_as_identity(name) if name else PUBLIC_SYSTEM_IDENTITY
    if options.get("tools"):
        preamble += "\n\n" + TOOL_EXECUTION_GUIDANCE
    systems = [preamble]
    rest = []
    for i, message in enumerate(messages):
        if message["role"] != "system":
            rest.append(message)
            continue
        content = message["content"]
        if isinstance(content, list):
            content = "".join(p["text"] for p in content)
            if not i:
                systems[0] += content
                continue
        systems.append(content)
    return [{"role": "system", "content": "\n\n".join(systems)}, *rest]


def _invalid(_):
    raise ValueError("Unsupported template input")


@lru_cache(maxsize=2)
def _template(path):
    # Use the local model's template only. Never interpret a caller's template.
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    source = Path(path).with_name("chat_template.jinja").read_text(encoding="utf-8")
    # HF generation markers track assistant masks, without emitting any tokens.
    source = re.sub(r"\s*\{%-\s*(?:end)?generation\s*-%\}\s*", "", source)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    # The production host has Jinja 3.0. Qwen uses the 3.1 items filter
    # inside a mapping guard when rendering assistant tool arguments.
    env.filters.setdefault("items", dict.items)
    env.globals["raise_exception"] = _invalid
    env.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False)
    return env.from_string(source)


def _text_messages(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            if any(p["type"] not in ("text", "input_text", "output_text") for p in content):
                raise ValueError("Visual inputs require the image processor")
            message = dict(message, content="".join(p["text"] for p in content))
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                fn = call["function"]
                arguments = fn["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("Invalid tool arguments")
                calls.append(dict(call, function=dict(fn, arguments=arguments)))
            message = dict(message, tool_calls=calls)
        yield message


# Each large encoding allocates Rust scratch buffers. Bound concurrent scratch
# memory across requests and worker threads without caching any customer text.
_ENCODING = threading.Lock()


def count_text(text, tokenizer):
    with _ENCODING:
        fast = getattr(tokenizer, "encode_batch_fast", None)
        if fast is not None:
            return len(fast([text], add_special_tokens=False)[0])
        return len(tokenizer.encode(text, add_special_tokens=False))


def count_prompt(messages, options, tokenizer, path, *, allow_literals=False):
    """Return the rendered text input length, or None to defer unsupported cases."""
    try:
        messages = list(_text_messages(_gateway_messages(messages, options)))
        tools = options.get("tools") or []
        # Preserve the public count endpoint's bridge fallback and the strict
        # native shortcut. Internal calls count the rendered text directly,
        # without expanding NULs to six JSON characters or rejecting literals.
        if not allow_literals:
            raw = json.dumps((messages, tools), ensure_ascii=False, allow_nan=False)
            if len(raw) > 8_000_000 or "<|" in raw or "<think>" in raw or "</think>" in raw:
                return None
        kwargs = options.get("chat_template_kwargs") or {}
        effort = options.get("reasoning_effort") or kwargs.get("reasoning_effort", "low")
        # Mirror the gateway and D12 shim normalization of thinking options.
        off = (options.get("enable_thinking") is False or kwargs.get("enable_thinking") is False
               or effort in ("off", "none", "0", "false"))
        effort = {"minimal": "low", "medium": "low", "max": "high"}.get(effort, effort)
        rendered = _template(path).render(
            messages=messages, tools=tools, add_generation_prompt=True,
            enable_thinking=not off, reasoning_effort="off" if off else effort,
            preserve_thinking=kwargs.get("preserve_thinking", True))
        return count_text(rendered, tokenizer)
    except Exception:
        # Rust tokenizer and Jinja failures must be eligible for bridge fallback.
        return None


@lru_cache(maxsize=1)
def local_tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(path)
