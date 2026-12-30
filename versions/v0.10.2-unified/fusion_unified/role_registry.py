"""Route logical roles to one eligible endpoint. All deadlines are monotonic."""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
from urllib.parse import urlsplit

ROLES = ("primary_writer", "long_reader", "planner", "critic", "auditor", "synthesizer")
ProbeKind = Literal["none", "prometheus_vllm", "gateway_health"]
TrafficClass = Literal["foreground", "background"]


@dataclass(frozen=True)
class RoleEndpointSpec:
    endpoint_id: str
    protocol: Literal["openai", "anthropic"] = "openai"
    base_url: str = ""
    model: str = ""
    api_key_env: str | None = None
    api_key_file: str | None = None
    max_context_tokens: int = 128_000
    max_output_tokens: int = 8_192
    probe_kind: ProbeKind = "none"
    probe_url: str | None = None
    idle_only: bool = False
    max_running_green: int = 2
    max_running_yellow: int = 4
    max_kv_usage: float = 0.60
    timeout_seconds: float = 20.0
    traffic_class: TrafficClass = "background"
    strip_gateway_metadata: bool = False
    priority: int = 100
    green_only: bool = False
    allow_reader_fallback: bool = True

    def __post_init__(self):
        if not self.endpoint_id or self.protocol not in ("openai", "anthropic"):
            raise ValueError("Invalid endpoint")
        if self.probe_kind not in ("none", "prometheus_vllm", "gateway_health"):
            raise ValueError("Invalid probe kind")
        if self.traffic_class not in ("foreground", "background"):
            raise ValueError("Invalid traffic class")
        if (min(self.max_context_tokens, self.max_output_tokens, self.timeout_seconds) <= 0
                or not math.isfinite(self.timeout_seconds) or not 0 <= self.max_kv_usage <= 1):
            raise ValueError("Invalid endpoint budget")


@dataclass(frozen=True)
class RoleCallResult:
    role: str
    endpoint_id: str
    content: str
    tool_calls: tuple[dict[str, Any], ...] = ()
    finish_reason: str = "stop"
    usage: Mapping[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0
    degraded: bool = False
    stop_sequence: str | None = None


class RoleUnavailable(RuntimeError):
    """Sanitized, non-retriable failure."""


@dataclass(frozen=True)
class ProbeStatus:
    running: int
    waiting: int
    kv_usage: float | None = None
    max_active: int | None = None

    def __post_init__(self):
        counts = (self.running, self.waiting)
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Invalid probe counts")
        if self.max_active is not None and (type(self.max_active) is not int or self.max_active <= 0):
            raise ValueError("Invalid gateway capacity")
        if self.kv_usage is not None and not 0 <= self.kv_usage <= 1:
            raise ValueError("Invalid cache utilization")


_METRIC = re.compile(
    r"(?:vllm:)?(num_requests_running|num_requests_waiting|(?:kv|gpu)_cache_usage_perc)"
    r"(?:\{.*\})?\s+(\S+)(?:\s+\d+)?"
)


def parse_prometheus_metrics(text: str) -> ProbeStatus:
    """Combine replicas conservatively: sum counts and use peak cache pressure."""
    counts = {}
    cache = []
    for line in text.splitlines():
        match = _METRIC.fullmatch(line.strip())
        if not match:
            continue
        name, sample = match.groups()
        number = float(sample)
        if not math.isfinite(number) or number < 0:
            raise ValueError("Invalid metric")
        if name.endswith("_perc"):
            cache.append(number)
        elif number.is_integer():
            counts[name] = counts.get(name, 0) + int(number)
        else:
            raise ValueError("Invalid count")
    return ProbeStatus(counts["num_requests_running"], counts["num_requests_waiting"],
                       max(cache, default=None))


def parse_gateway_health(data) -> ProbeStatus:
    if not isinstance(data, Mapping):
        data = json.loads(data)
    return ProbeStatus(data["active_requests"], data["queued_requests"], max_active=data["max_active"])


def _bounded(fn, timeout, *args):
    """Also enforce wall time for injected transports that ignore socket timeouts."""
    if timeout <= 0:
        raise TimeoutError
    result = Future()

    def run():
        try:
            result.set_result(fn(*args, timeout))
        except Exception as exc:
            result.set_exception(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return result.result(timeout=timeout)


def _http(url, timeout, headers, payload=None):
    """Single buffered request. No redirects, implicit proxy or automatic retries."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Invalid endpoint URL")
    conn = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    client = conn(parts.hostname, parts.port, timeout=timeout)
    path = (parts.path or "/") + ("?" + parts.query if parts.query else "")
    body = None if payload is None else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
    try:
        client.request("GET" if body is None else "POST", path, body, headers)
        response = client.getresponse()
        if response.status != 200:
            raise RoleUnavailable("upstream_error")
        return response.read().decode()
    finally:
        client.close()


def http_transport(spec, payload, headers, timeout):
    """POST a protocol-specific payload. Credential references are resolved only here."""
    headers = dict(headers, **{"Content-Type": "application/json"})
    anthropic = spec.protocol == "anthropic"
    if spec.api_key_env or spec.api_key_file:
        value = (os.environ[spec.api_key_env] if spec.api_key_env
                 else Path(spec.api_key_file).read_text(encoding="utf-8")).strip()
        if not value or "\n" in value or "\r" in value:
            raise ValueError("Invalid credential reference")
        if anthropic:
            headers["x-api-key"] = value
        else:
            headers["Authorization"] = "Bearer " + value
    base = spec.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return json.loads(_http(base + ("/messages" if anthropic else "/chat/completions"),
                            timeout, headers, payload))


def http_probe(spec, timeout):
    url = spec.probe_url
    if not url:
        base = spec.base_url.rstrip("/").removesuffix("/v1")
        url = base + ("/health" if spec.probe_kind == "gateway_health" else "/metrics")
    return _http(url, timeout, _headers(spec, "probe"))


def _headers(spec, role):
    # Writer priority is never inherited by background work routed to its pool.
    headers = {"X-Fusion-Over1M-No-Rescue": "1",
               "X-Fusion-Traffic-Class": spec.traffic_class if role == "primary_writer" else "background"}
    if spec.protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    return headers


def _blocks(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    result = []
    for block in content or ():
        if block.get("type") == "image_url":
            url = block["image_url"]["url"]
            if url.startswith("data:"):
                media, data = url[5:].split(";base64,", 1)
                source = dict(type="base64", media_type=media, data=data)
            else:
                source = dict(type="url", url=url)
            block = dict(type="image", source=source)
        result.append(block)
    return result


def _anthropic(payload):
    """Translate the normalized chat contract without editing the caller's history."""
    system = []
    messages = []
    for message in payload["messages"]:
        role = message["role"]
        content = _blocks(message.get("content"))
        if role in ("system", "developer"):
            system.extend(content)
            continue
        if role == "tool":
            role = "user"
            content = [dict(type="tool_result", tool_use_id=message["tool_call_id"], content=content)]
        for call in message.get("tool_calls") or ():
            fn = call["function"]
            content.append(dict(type="tool_use", id=call["id"], name=fn["name"],
                                input=json.loads(fn["arguments"])))
        messages.append(dict(role=role, content=content))
    if system:
        payload["system"] = system
    payload["messages"] = messages
    if "stop" in payload:
        stop = payload.pop("stop")
        payload["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    if "tools" in payload:
        payload["tools"] = [
            dict(name=fn["name"], description=fn.get("description", ""),
                 input_schema=fn.get("parameters", {"type": "object"}))
            for fn in (tool["function"] for tool in payload["tools"])
        ]
    parallel = payload.pop("parallel_tool_calls", True)
    if "tool_choice" in payload or not parallel:
        choice = payload.get("tool_choice", "auto")
        data = (dict(type="tool", name=choice["function"]["name"]) if isinstance(choice, Mapping)
                else dict(type="any" if choice == "required" else choice))
        if not parallel:
            data["disable_parallel_tool_use"] = True
        payload["tool_choice"] = data
    fmt = payload.pop("response_format", {})
    if fmt.get("type") in ("json_schema", "json_object"):
        schema = fmt["json_schema"]["schema"] if fmt["type"] == "json_schema" else {"type": "object"}
        payload["output_config"] = {"format": dict(type="json_schema", schema=schema)}
    return payload


def _decode(data, role, endpoint_id):
    if isinstance(data, RoleCallResult):
        return replace(data, role=role, endpoint_id=endpoint_id)
    usage = data.get("usage") or {}
    if "choices" in data:
        if not isinstance(data["choices"], list) or len(data["choices"]) != 1:
            raise ValueError("Expected a single choice")
        choice = data["choices"][0]
        message = choice["message"]
        if message.get("role", "assistant") != "assistant":
            raise ValueError("Expected an assistant message")
        return RoleCallResult(role, endpoint_id, message.get("content") or "",
                              tuple(message.get("tool_calls") or ()), choice.get("finish_reason", "stop"),
                              usage, stop_sequence=choice.get("stop_sequence"))
    text, calls = [], []
    for block in data["content"]:
        if block["type"] == "text":
            text.append(block["text"])
        elif block["type"] == "tool_use":
            calls.append(dict(type="function", id=block["id"], function={
                "name": block["name"], "arguments": json.dumps(block["input"], ensure_ascii=False)}))
    finish = {"max_tokens": "length", "end_turn": "stop", "stop_sequence": "stop",
              "tool_use": "tool_calls"}[data["stop_reason"]]
    prompt = sum(usage.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens",
                                               "cache_read_input_tokens"))
    output = usage.get("output_tokens", 0)
    return RoleCallResult(role, endpoint_id, "".join(text), tuple(calls), finish,
                          dict(prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output),
                          stop_sequence=data.get("stop_sequence"))


class CapabilityRoleRegistry:
    def __init__(self, roles, transport=None, probe_transport=None, *, probe_ttl_seconds=2.0,
                 clock=time.monotonic):
        if not roles.get("primary_writer") or set(roles) - set(ROLES):
            raise ValueError("Expected standard roles and a primary_writer")
        self.roles = {}
        for role in ROLES:
            specs = (s if isinstance(s, RoleEndpointSpec) else RoleEndpointSpec(**s)
                     for s in roles.get(role, ()))
            self.roles[role] = tuple(sorted(specs, key=lambda s: s.priority))
        self.transport = transport or http_transport
        self.probe_transport = probe_transport or http_probe
        self._ttl = probe_ttl_seconds
        self._clock = clock
        self._cache = {}
        self._lock = threading.Lock()
        self._idle_locks = {spec.endpoint_id: threading.Lock()
                            for specs in self.roles.values() for spec in specs if spec.idle_only}

    @classmethod
    def from_config_dict(cls, raw, **kwargs):
        return cls(raw.get("roles", raw), **kwargs)

    @classmethod
    def from_config_file(cls, path, **kwargs):
        return cls.from_config_dict(json.loads(Path(path).read_text(encoding="utf-8")), **kwargs)

    def max_context_for(self, role: str) -> int | None:
        specs = self.roles.get(role, ())
        if not specs and role in ("long_reader", "synthesizer"):
            specs = self.roles["primary_writer"]
        return max((s.max_context_tokens for s in specs), default=None)

    def _probe(self, spec, timeout):
        key = (spec.probe_kind, spec.probe_url or spec.base_url or spec.endpoint_id)
        with self._lock:
            if key in self._cache:
                expires, status = self._cache[key]
                if expires > self._clock():
                    return status
        try:
            status = _bounded(self.probe_transport, timeout, spec)
            if not isinstance(status, ProbeStatus):
                if spec.probe_kind == "gateway_health":
                    status = parse_gateway_health(status)
                else:
                    status = parse_prometheus_metrics(status)
        except Exception:
            status = None
        with self._lock:
            self._cache[key] = (self._clock() + self._ttl, status)
        return status

    def _available(self, spec, pool_tier, timeout):
        if spec.green_only and pool_tier != "green":
            return False
        if spec.idle_only and self._idle_locks[spec.endpoint_id].locked():
            return False
        if spec.probe_kind == "none":
            return not spec.idle_only
        status = self._probe(spec, timeout)
        if status is None or status.waiting or (spec.idle_only and status.running):
            return False
        if status.kv_usage is not None and status.kv_usage >= spec.max_kv_usage:
            return False
        if status.max_active is not None and status.running >= status.max_active:
            return False
        cap = spec.max_running_green if pool_tier == "green" else spec.max_running_yellow
        return status.running < cap

    def _dispatch(self, spec, payload, headers, timeout):
        # A cached idle probe must not authorize overlapping local borrowers.
        # Keep this reservation until transport returns, even if its caller timed out.
        if not spec.idle_only:
            return self.transport(spec, payload, headers, timeout)
        lock = self._idle_locks[spec.endpoint_id]
        if not lock.acquire(blocking=False):
            raise RoleUnavailable("upstream_busy_shed")
        try:
            return self.transport(spec, payload, headers, timeout)
        finally:
            lock.release()

    def invoke(self, role: str, messages: Sequence[Mapping[str, Any]], *, prompt_tokens_est: int,
               max_tokens: int, deadline: float, pool_tier: str = "green", optional: bool = False,
               response_format=None, tools=None, temperature: float = 0.0, cancel_token=None,
               **options) -> RoleCallResult | None:
        """Filter before dispatch. A dispatched request is never retried, even on timeout."""
        if role not in ROLES or prompt_tokens_est < 0 or max_tokens <= 0:
            raise ValueError("Invalid role or token budget")
        specs = self.roles[role]
        if role != "primary_writer" and (not optional or
                                         (not specs and role in ("synthesizer", "long_reader"))):
            specs += tuple(s for s in self.roles["primary_writer"] if s not in specs
                           and (role != "long_reader" or s.allow_reader_fallback))
        for index, spec in enumerate(specs):
            start = self._clock()
            if start >= deadline or (cancel_token is not None and cancel_token.is_set()):
                break
            if max_tokens > spec.max_output_tokens or prompt_tokens_est + max_tokens > spec.max_context_tokens:
                continue
            cutoff = min(deadline, start + spec.timeout_seconds)
            if not self._available(spec, pool_tier, min(1.0, cutoff - start)):
                continue
            payload = {k: v for k, v in options.items() if k in (
                "tool_choice", "parallel_tool_calls", "stop", "metadata", "top_p", "seed",
                "presence_penalty", "frequency_penalty", "stop_sequences", "system") and v is not None}
            payload.update(model=spec.model, messages=list(messages), max_tokens=max_tokens,
                           temperature=temperature, stream=False)
            if spec.strip_gateway_metadata:
                payload.pop("metadata", None)
            if response_format is not None:
                payload["response_format"] = response_format
            if tools is not None:
                payload["tools"] = list(tools)
            try:
                if spec.protocol == "anthropic":
                    payload = _anthropic(payload)
                if cancel_token is not None and cancel_token.is_set():
                    break
                raw = _bounded(self._dispatch, cutoff - self._clock(), spec, payload, _headers(spec, role))
                result = _decode(raw, role, spec.endpoint_id)
                if (not isinstance(result.usage, Mapping) or not isinstance(result.content, str)
                        or not math.isfinite(result.latency_seconds)):
                    raise ValueError("Invalid upstream response")
                if self._clock() > cutoff:
                    break
                fallback = index > 0 or spec not in self.roles[role]
                return replace(result, degraded=result.degraded or fallback,
                               latency_seconds=result.latency_seconds or self._clock() - start)
            except Exception:
                break
        if not optional:
            raise RoleUnavailable("deadline" if self._clock() >= deadline else "upstream_unavailable")
        return None


from_config_dict = CapabilityRoleRegistry.from_config_dict
from_config_file = CapabilityRoleRegistry.from_config_file
