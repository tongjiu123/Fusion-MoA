#!/usr/bin/env python3
"""Fusion-MoA backup router (plugin, separate process).

Callers keep the model names they already use (kimi-k3, kimi-k3.1, glm-5.3,
deepseek-v4.1-flash, ...). For each model the router can forward to that model's own
server first; when that server is unreachable, times out, or answers 408/429/5xx, the
same request goes to Fusion-MoA instead. A model without a primary server goes straight
to Fusion-MoA, so the router can also be registered directly as a backup channel.

Fusion-MoA itself is not modified: the router only calls its OpenAI endpoint (gateway)
and its Anthropic endpoint (Claude bridge). Responses from Fusion-MoA carry the model
name the caller asked for and the usage fields that model family normally returns.

Endpoints: POST /v1/chat/completions, POST /v1/messages, POST /v1/messages/count_tokens,
GET /v1/models, GET /health. Python 3.8+; tokenizers is optional.

Usage: python3 -u backup_router.py --config backup_router.json
"""

import argparse
import base64
import collections
import errno
import functools
import hashlib
import hmac
import http.client
import importlib.util
import ipaddress
import itertools
import json
import re
import os
import select
import signal
import socket
import threading
import time
import uuid
import socketserver
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, OrderedDict, Tuple
from urllib.parse import urljoin, urlsplit
import urllib.request

try:
    import resource
except ImportError:
    resource = None

FALLBACK_STATUS = {408, 429, 500, 502, 503, 504, 529}
# Request fields only some vendors accept; Fusion-MoA does not need them.
VENDOR_ONLY_FIELDS = ("do_sample", "request_id", "user_id", "tool_stream", "watermark_enabled",
                      "sensitive_word_check", "meta", "extra", "reasoning_split",
                      "mask_sensitive_info", "group_id", "reply_constraints", "tokens_to_generate")
VENDOR_ONLY_MESSAGE_FIELDS = ("partial", "prefix", "reasoning_details")
# D12 spends the thinking block from max_tokens, so a small budget returns a finished thought
# and an empty answer (measured: 64 -> 0 content tokens). Below this budget thinking is turned
# off (unless the caller asked for it) so the whole budget goes to the answer; max_tokens itself
# is never changed, so a caller's max_tokens=4 comes back as 4 tokens with finish_reason "length".
SMALL_BUDGET_TOKENS = 1024
THINKING_POLICIES = {"passthrough", "cap-medium", "cap-low", "default-off", "default-off-cap-low", "force-off"}
_THINKING_CAPS = {"cap-medium": ("high", 8192), "cap-low": ("low", 2048)}
_HIGH_THINKING_EFFORTS = {"max", "high", "xhigh"}
_THINKING_OFF_EFFORTS = {"none", "off", "false", "0"}
# The Gateway accepts inline Base64 PNG/JPEG only. Agents send screenshots as https links, and
# new-api adds a "MimeType" key next to "url"; both were refused with a 400.
IMAGE_KEYS = ("url", "detail")
MAX_IMAGE_BYTES = 10 * 1024 * 1024
# URL -> (expiration, data URL, size in bytes)
IMAGE_CACHE: OrderedDict[str, Tuple[float, str, int]] = collections.OrderedDict()
# URL -> expiration, for failed remote image fetches.
IMAGE_NEG_CACHE: OrderedDict[str, float] = collections.OrderedDict()
IMAGE_CACHE_LOCK = threading.Lock()
IMAGE_CACHE_MAX_ENTRIES = int(os.environ.get("ROUTER_IMAGE_CACHE_MAX_ENTRIES", "256"))
IMAGE_CACHE_MAX_BYTES = int(os.environ.get("ROUTER_IMAGE_CACHE_MAX_BYTES", str(128 * 1024 * 1024)))
IMAGE_CACHE_TTL_SECONDS = float(os.environ.get("ROUTER_IMAGE_CACHE_TTL_SECONDS", "1800"))
IMAGE_NEG_CACHE_MAX_ENTRIES = int(os.environ.get("ROUTER_IMAGE_NEG_CACHE_MAX_ENTRIES", "512"))
IMAGE_NEG_CACHE_TTL_SECONDS = float(os.environ.get("ROUTER_IMAGE_NEG_CACHE_TTL_SECONDS", "90.0"))
IMAGE_FETCH_REQUEST_BUDGET_SECONDS = float(os.environ.get("ROUTER_IMAGE_FETCH_BUDGET_SECONDS", "20.0"))
IMAGE_FETCH_PER_URL_TIMEOUT_SECONDS = float(os.environ.get("ROUTER_IMAGE_FETCH_TIMEOUT_SECONDS", "8.0"))
_image_fetch_slots = threading.BoundedSemaphore(24)
MAX_REQUEST_BYTES = int(os.environ.get("ROUTER_MAX_REQUEST_BYTES", str(200 * 1024 * 1024)))
# How long a streamed answer may wait for its first data event before the 200 status line is
# sent anyway (see relay_fusion). Keep-alive comments arrive every 15 s meanwhile.
# NO_EMPTY_200 (2026-11-24)：60 秒太短。网关的排队超时是 900 秒，排队期间只有心跳、
# 没有 data 事件，60 秒一到就把 200 发出去了；之后请求失败就成了「成功但 0 token」，
# 中继照样按输入计费（11-23 夜 6.5 小时里 7,241 条就是这么来的）。
# 设成略高于排队超时，让排队期间的任何失败都落在「还没发 200」的窗口里。
# 代价：最坏情况调用方要等 16 分钟才拿到响应头；拿不到的话中继侧是未计费的失败，
# 比「计费的空响应」好。正常请求首字约 30 秒就提交 200，不受影响。
# EMPTY_200_HOLD (2026-11-27)：960 仍然留了一个缝 —— 超长预填充的首字可以要 1,458 秒
# （11-26 实测 6 条、11-25 7 条等到了 960 秒上限），hold 一到期 200 就发出去，之后失败
# 又成了「计费的空响应」。设成和本进程对上游的超时一样长，这个缝就没有了：任何在第一个
# data 事件之前的失败都返回真错误码。代价是最坏情况调用方等不到响应头就自己超时 ——
# 那在中继侧是未计费的失败，仍然比计费的空响应好。
SSE_HOLD_SECONDS = 7200
CALLER_READ_TIMEOUT_SECONDS = float(os.environ.get("ROUTER_CALLER_READ_TIMEOUT_SECONDS", "180.0"))
CALLER_KEEPALIVE_IDLE_SECONDS = int(os.environ.get("ROUTER_CALLER_KEEPALIVE_IDLE_SECONDS", "60"))
CALLER_KEEPALIVE_INTERVAL_SECONDS = int(os.environ.get("ROUTER_CALLER_KEEPALIVE_INTERVAL_SECONDS", "15"))
CALLER_KEEPALIVE_COUNT = int(os.environ.get("ROUTER_CALLER_KEEPALIVE_COUNT", "4"))
KIMI_DEFAULT_REPETITION_PENALTY = float(os.environ.get("ROUTER_KIMI_REPETITION_PENALTY", "1.05"))
CAPTURE_QUEUE_MAX_ITEMS = int(os.environ.get("ROUTER_CAPTURE_QUEUE_MAX_ITEMS", "4096"))
CAPTURE_QUEUE_MAX_BYTES = int(os.environ.get("ROUTER_CAPTURE_QUEUE_MAX_BYTES", str(512 * 1024 * 1024)))
CAPTURE_RESPONSE_MAX_BYTES = int(os.environ.get("ROUTER_CAPTURE_RESPONSE_MAX_BYTES", str(64 * 1024 * 1024)))
# How long to keep waiting while the backend is away - a planned restart (503) or a crashed
# D12 (502 / refused connection) - instead of passing the error to the caller. Long enough to
# cover the slowest real case: a D12 restart measured 4 min 46 s, and a supervisor-driven
# crash recovery is that plus about 20 s of detection. Callers' own timeouts are 7200 s.
MAINTENANCE_WAIT_SECONDS = 600
MAINTENANCE_POLL_SECONDS = 2.0
# Skip a peer that is away or full when another peer is available. Only an unavailable
# last peer enters the maintenance wait.
PEER_AWAY = "peer_away"
PEER_AWAY_STREAM = "peer_away_stream"
STREAM_HANDOFF_MAX_RETRIES = max(0, int(os.environ.get("ROUTER_STREAM_HANDOFF_MAX_RETRIES", "2")))
STREAM_HANDOFF_STATUSES = frozenset({429, 500, 502, 503, 504})
_peer_turn = itertools.count()
# Strict round-robin is wrong for this workload: one executor serves a single 1M-context
# request at a time (max_num_seqs 4, but KV capacity admits one), and a real request runs
# 20-30 minutes, so alternating blindly parks a new caller behind half an hour of work
# while the other executor sits empty. Ask each executor how deep its queue is instead.
# Cached for LOAD_TTL_SECONDS: two readings per request would add their own latency, and a
# request measured in minutes does not need a fresher number than this.
LOAD_TTL_SECONDS = 2.0
LOAD_TIMEOUT_SECONDS = 1.0
LOAD_STALE_MAX_SECONDS = float(os.environ.get("ROUTER_LOAD_STALE_MAX_SECONDS", "10.0"))
_load_probe_pool = ThreadPoolExecutor(max_workers=24, thread_name_prefix="load-probe")
_health_probe_pool = ThreadPoolExecutor(max_workers=24, thread_name_prefix="health-probe")
HEALTH_PROBE_TTL_SECONDS = 1.5
_health_probe_lock = threading.Lock()
_health_probe_cache = None
_health_probe_futures: List["Future[str]"] = []
KV_METRICS_TTL_SECONDS = float(os.environ.get("ROUTER_KV_METRICS_TTL_SECONDS", "2.0"))
KV_METRICS_STALE_MAX_SECONDS = float(os.environ.get("ROUTER_KV_METRICS_STALE_MAX_SECONDS", "15.0"))
KV_METRICS_TIMEOUT_SECONDS = float(os.environ.get("ROUTER_KV_METRICS_TIMEOUT_SECONDS", "0.8"))
KV_PRESSURE_THRESHOLD = float(os.environ.get("ROUTER_KV_PRESSURE_THRESHOLD", "0.70"))
KV_PRESSURE_MAX_PENALTY = float(os.environ.get("ROUTER_KV_PRESSURE_MAX_PENALTY", "12.0"))
CONGESTION_SKIP_MOA_QUEUED = int(os.environ.get("ROUTER_CONGESTION_SKIP_MOA_QUEUED", "1"))
CONGESTION_SKIP_MOA_ACTIVE_RATIO = float(os.environ.get("ROUTER_CONGESTION_SKIP_MOA_ACTIVE_RATIO", "0.25"))
CONGESTION_SKIP_MOA_HEAVY_WEIGHT = float(os.environ.get("ROUTER_CONGESTION_SKIP_MOA_HEAVY_WEIGHT", "2.0"))
CONGESTION_SKIP_MOA_REQUEST_BYTES = int(os.environ.get("ROUTER_CONGESTION_SKIP_MOA_REQUEST_BYTES", str(128 * 1024)))
FAST_REJECT_OVER_1M = os.environ.get("ROUTER_FAST_REJECT_OVER_1M", "1") != "0"
MAX_CONTEXT_TOKENS = int(os.environ.get("ROUTER_MAX_CONTEXT_TOKENS", "1048576"))
OVER1M_SAFETY_MARGIN = max(0, int(os.environ.get("ROUTER_OVER1M_SAFETY_MARGIN", "4096")))
OVER1M_MIN_TEXT_CHARS = int(os.environ.get("ROUTER_OVER1M_MIN_TEXT_CHARS", "1500000"))
OVER1M_TOKENIZER_PATH = os.environ.get(
    "ROUTER_OVER1M_TOKENIZER_PATH", "")
OVER1M_HARD_CHAR_CAP = int(os.environ.get("ROUTER_OVER1M_HARD_CHAR_CAP", "12000000"))
OVER1M_CACHE_MAX = int(os.environ.get("ROUTER_OVER1M_CACHE_MAX", "512"))
OVER1M_CACHE_TTL = float(os.environ.get("ROUTER_OVER1M_CACHE_TTL", "600.0"))
OVER1M_DEFAULT_OUTPUT_RESERVE = max(0, int(os.environ.get("ROUTER_OVER1M_DEFAULT_OUTPUT_RESERVE", "32768")))
OVER1M_MODELS = {"fusion-moa-v0948-general", "fusion-moa-v0948-solo-d12"}
OVER1M_PATHS = {"/chat/completions", "/messages"}
OVER1M_CACHE_HEADERS = ("anthropic-version", "anthropic-beta", "x-fusion-task-id", "accept")
OVER1M_CHUNK_CHARS = 512 * 1024
_OVER1M_DIGEST = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
_OVER1M_FENCE = re.compile(r"[0-9]|\n(?=[A-Za-z])")
_OVER1M_CONTEXT_ERROR = re.compile(
    r"^(?:This model's |The )?maximum context length\b|\bmaximum context length is [0-9,]+ tokens\b",
    re.IGNORECASE,
)
_OVER1M_TOKENIZER_LOCK = threading.Lock()
_OVER1M_SLOTS = threading.BoundedSemaphore(4)
_OVER1M_UNLOADED = object()
_OVER1M_TOKENIZER = _OVER1M_UNLOADED


def over1m_tokenizer():
    global _OVER1M_TOKENIZER
    with _OVER1M_TOKENIZER_LOCK:
        if _OVER1M_TOKENIZER is _OVER1M_UNLOADED:
            _OVER1M_TOKENIZER = None
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            try:
                with open(OVER1M_TOKENIZER_PATH, "rb") as source:
                    digest = hashlib.sha256(source.read()).hexdigest()
                if digest != _OVER1M_DIGEST:
                    # The boundary proof and stdlib bound both apply to the pinned vocabulary.
                    _OVER1M_TOKENIZER = False
                else:
                    from tokenizers import Tokenizer
                    _OVER1M_TOKENIZER = Tokenizer.from_file(OVER1M_TOKENIZER_PATH)
            except (ImportError, OSError):
                pass
            except Exception:
                # The Rust binding raises an untyped Exception for a tokenizer load failure.
                _OVER1M_TOKENIZER = False
        return _OVER1M_TOKENIZER


@functools.lru_cache(maxsize=1)
def _prompt_counter():
    """Load the sibling's pure counting helper without importing the sidecar runtime."""
    plugins = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    path = os.path.join(plugins, "over1m_sidecar", "token_count.py")
    spec = importlib.util.spec_from_file_location("_fusion_token_count", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.count_prompt


def _count_text(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list) or not content:
        raise ValueError("missing text")
    # A visual patch count needs the actual processor and image dimensions. Never
    # tokenize base64, fetch caller-supplied URLs or count a placeholder as pixels.
    if any(p.get("type") != "text" for p in content):
        raise ValueError("unsupported block")
    return "".join(p["text"] for p in content)


def anthropic_input_tokens(body):
    """Return the rendered Qwen input length or defer to the original bridge."""
    try:
        if (not isinstance(body.get("messages"), list) or not body["messages"]
                or len(body["messages"]) > 4096 or "chat_template" in body):
            return None
        messages = []
        if body.get("system"):
            messages.append({"role": "system", "content": _count_text(body["system"])})
        for turn in body["messages"]:
            role, content = turn["role"], turn["content"]
            if role not in ("user", "assistant"):
                return None
            calls = []
            reasoning = []
            if isinstance(content, list):
                text = []
                for block in content:
                    kind = block["type"]
                    if kind == "tool_use" and role == "assistant" and isinstance(block["input"], dict):
                        calls.append({"type": "function", "id": block["id"], "function": {
                            "name": block["name"], "arguments": block["input"]}})
                    elif kind == "thinking" and role == "assistant" and isinstance(block.get("thinking"), str):
                        reasoning.append(block["thinking"])
                    elif kind == "tool_result" and role == "user" and not block.get("is_error"):
                        if text:
                            return None
                        messages.append({"role": "tool", "tool_call_id": block["tool_use_id"],
                                         "content": _count_text(block["content"])})
                    elif kind == "text":
                        text.append(block)
                    else:
                        return None
                if not text and not calls and not reasoning:
                    if not content:
                        return None
                    continue
                content = _count_text(text) if text else ""
            message = {"role": role, "content": _count_text(content)}
            if reasoning:
                message["reasoning_content"] = "".join(reasoning)
            if calls:
                message["tool_calls"] = calls
            messages.append(message)
        options = dict(body)
        if body.get("tools"):
            tools = []
            for tool in body["tools"]:
                if tool.get("type", "custom") != "custom" or not isinstance(tool["input_schema"], dict):
                    return None
                function = {"name": tool["name"]}
                if "description" in tool:
                    function["description"] = tool["description"]
                function["parameters"] = tool["input_schema"]
                tools.append({"type": "function", "function": function})
            options["tools"] = tools
        with _OVER1M_SLOTS:
            tokenizer = over1m_tokenizer()
            if not tokenizer:
                return None
            count = _prompt_counter()(messages, options, tokenizer, OVER1M_TOKENIZER_PATH)
            return count if type(count) is int and count > 0 else None
    except Exception:
        # This is an optional fast path. Missing template/dependencies, unsupported
        # content or a tokenizer failure must retain the bridge's previous behavior.
        return None


def over1m_text(body, anthropic):
    """Yield original text spans that the Fusion chat pipeline preserves."""
    def content_text(content):
        if isinstance(content, str):
            yield content
        elif isinstance(content, list):
            for part in content:
                if (isinstance(part, dict) and part.get("type") == "text"
                        and isinstance(part.get("text"), str)):
                    yield part["text"]

    if anthropic:
        yield from content_text(body.get("system"))
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if (isinstance(message, dict)
                    and message.get("role") in ("system", "developer", "user", "assistant", "tool")):
                yield from content_text(message.get("content"))
    # Tool definitions can be filtered and tool calls repaired/re-serialized before D12.
    # Their JSON serialization is therefore unsuitable as evidence of input tokens.


def over1m_chunks(text):
    """Use only interiors bounded by Qwen pre-tokenizer cuts."""
    # NFC and the tokenizer's literal added tokens cannot span these cuts. The Split regex
    # isolates each digit, and a newline immediately followed by an ASCII letter always
    # ends a pre-token before that letter. So BPE runs on exactly the same units inside
    # each cut, even when the template joins or trims content. Discard unproven edges.
    cut = _OVER1M_FENCE.search(text)
    while cut:
        start = cut.end()
        limit = min(start + OVER1M_CHUNK_CHARS, len(text))
        cut = None
        for match in _OVER1M_FENCE.finditer(text, max(start, limit - 256), limit):
            cut = match
        if cut is None:
            cut = _OVER1M_FENCE.search(text, start, limit)
        if cut is None:
            cut = _OVER1M_FENCE.search(text, limit)
        else:
            yield text[start:cut.end()]


def over1m_lower_bound(segments, chars, stop_after):
    """Return a proven token count, stopping as soon as the caller's threshold is exceeded."""
    with _OVER1M_SLOTS:
        tokenizer = over1m_tokenizer()
        if tokenizer is False:
            return 0
        if tokenizer is None:
            if chars <= OVER1M_HARD_CHAR_CAP:
                return 0
            # Qwen can use one token for up to 128 bytes, so the character cap alone
            # cannot prove overflow. Every ASCII digit is its own token in this model.
            return sum(text.count(digit) for text in segments for digit in "0123456789")
        count = 0
        encode_fast = getattr(tokenizer, "encode_batch_fast", None)
        try:
            for text in segments:
                for chunk in over1m_chunks(text):
                    if encode_fast is None:
                        count += len(tokenizer.encode(chunk, add_special_tokens=False))
                    else:
                        count += len(encode_fast([chunk], add_special_tokens=False)[0])
                    if count > stop_after:
                        return count
        except Exception:
            # Inputs unsupported by the optional Rust binding still get upstream validation.
            return 0
        return count


def over1m_output_budget(body):
    """Configured initial output budget, for diagnostics only; the shim can clamp it."""
    limit = body.get("max_tokens", body.get("max_completion_tokens"))
    if limit is None:
        return OVER1M_DEFAULT_OUTPUT_RESERVE
    return min(limit, OVER1M_DEFAULT_OUTPUT_RESERVE) if type(limit) is int and limit > 0 else 0


def confirmed_overflow_count(message):
    """Accept only consistent, input-only overflow reports from the engine or shim."""
    direct = re.fullmatch(
        r"This model's maximum context length is (\d{1,10}) tokens\. However, your prompt "
        r"contains (\d{1,10}) input tokens, which exceeds this limit even without any output "
        r"tokens\. Please reduce the length of the input prompt\. "
        r"\(parameter=input_tokens, value=(\d{1,10})\)", message)
    if direct:
        limit, prompt, verified = map(int, direct.groups())
        if limit == MAX_CONTEXT_TOKENS and prompt == verified and prompt > limit:
            return prompt
        return None
    match = re.match(
        r"This model's maximum context length is (\d{1,10}) tokens\. However, you requested "
        r"(\d{1,10}) output tokens and your prompt contains at least (\d{1,10}) input tokens, "
        r"for a total of at least (\d{1,10}) tokens\. Please reduce the length of the "
        r"input prompt or the number of requested output tokens\. "
        r"\(parameter=input_tokens, value=(\d{1,10})\) The prompt alone is (\d{1,10}) tokens over "
        r"the window, so no output budget can make it fit\.", message)
    if match:
        limit, requested, prompt, total, verified, over = map(int, match.groups())
        if (limit == MAX_CONTEXT_TOKENS and prompt == verified and prompt + requested == total
                and prompt - limit == over and over > 0):
            return verified
    return None


def over1m_preflight(body, anthropic):
    # A caller-supplied render or truncation rule may remove the original text.
    if any(k in body for k in ("chat_template", "truncate_prompt_tokens", "prompt_embeds")):
        return None
    kwargs = body.get("chat_template_kwargs")
    if isinstance(kwargs, dict) and "messages" in kwargs:
        return None
    segments = list(over1m_text(body, anthropic))
    chars = sum(map(len, segments))
    if chars < OVER1M_MIN_TEXT_CHARS:
        return None
    threshold = MAX_CONTEXT_TOKENS + OVER1M_SAFETY_MARGIN
    count = over1m_lower_bound(segments, chars, threshold)
    if count <= threshold:
        return None
    return (
        "This model's maximum context length is %d tokens. Your prompt contains at least "
        "%d input tokens. Please reduce the length of the input messages."
        % (MAX_CONTEXT_TOKENS, count), count,
    )


class Over1MCache:
    def __init__(self):
        self.entries = collections.OrderedDict()
        self.sizes = collections.Counter()
        self.lock = threading.Lock()

    @staticmethod
    def key(raw, path, headers):
        # The full body includes the requested model and completion budget. The cache is
        # per Config, and the endpoint and forwarded headers can also affect conversion.
        variant = tuple(headers.get(name) for name in OVER1M_CACHE_HEADERS)
        return len(raw), path, hashlib.sha256(repr(variant).encode()).digest(), hashlib.sha256(raw).digest()

    def has_size(self, size):
        return size in self.sizes

    def _remove_size(self, size):
        self.sizes[size] -= 1
        if not self.sizes[size]:
            del self.sizes[size]

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None:
                expires, result = entry
                if time.monotonic() < expires:
                    self.entries.move_to_end(key)
                    return result
                del self.entries[key]
                self._remove_size(key[0])
        return None

    def put(self, key, result):
        if OVER1M_CACHE_MAX <= 0 or OVER1M_CACHE_TTL <= 0:
            return
        with self.lock:
            if key not in self.entries:
                self.sizes[key[0]] += 1
            self.entries[key] = time.monotonic() + OVER1M_CACHE_TTL, result
            self.entries.move_to_end(key)
            if len(self.entries) > OVER1M_CACHE_MAX:
                old, _ = self.entries.popitem(last=False)
                self._remove_size(old[0])


def _parse_gateway_health(body):
    """Read the gateway admission counts, which are unavailable in engine metrics."""
    try:
        doc = json.loads(body)
        if not isinstance(doc, dict) or "active_requests" not in doc:
            return None
        active = int(doc["active_requests"] or 0)
        queued = int(doc.get("queued_requests") or 0)
    except (TypeError, ValueError, OverflowError):
        return None
    try:
        max_active = int(doc.get("max_active_requests") or 0)
    except (TypeError, ValueError, OverflowError):
        max_active = 0  # Older peers can still report load without a usable capacity.
    return {"active": active, "queued": queued, "max_active": max_active}


def _parse_vllm_load(body):
    """`num_requests_running + num_requests_waiting` from vLLM's Prometheus text, or None.

    Kept as a fallback so a peer whose load_url still points at :19390/metrics keeps
    working, and so a gateway that stops answering does not silently read as empty."""
    running = waiting = None
    for line in body.splitlines():
        # Match the exact metric, not the num_requests_waiting_by_reason breakdown.
        if line.startswith("vllm:num_requests_running{"):
            try:
                running = float(line.rsplit(" ", 1)[-1])
            except ValueError:
                return None
        elif line.startswith("vllm:num_requests_waiting{"):
            try:
                waiting = float(line.rsplit(" ", 1)[-1])
            except ValueError:
                return None
    if running is None or waiting is None:
        return None
    return running + waiting


_VLLM_KV_SAMPLE = re.compile(
    r'^vllm:kv_cache_usage_perc(?:\{(?:[^"{}]|"(?:[^"\\]|\\.)*")*\})?'
    r'[ \t]+([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)'
    r'(?:[ \t]+[+-]?[0-9]+)?[ \t]*$'
)


def _parse_vllm_kv_usage(body):
    """Return the highest valid KV usage across the engine's Prometheus series."""
    if isinstance(body, bytes):
        body = body.decode("utf-8", "replace")
    usage = None
    for line in body.splitlines():
        sample = _VLLM_KV_SAMPLE.match(line.strip())
        if sample is None:
            continue
        value = float(sample[1])
        if 0.0 <= value <= 2.0 and (usage is None or value > usage):
            usage = value
    return None if usage is None else min(1.0, usage)


def kv_pressure_penalty(usage, threshold=None, max_penalty=None):
    """Scale the penalty linearly between the threshold and full utilization."""
    if threshold is None:
        threshold = KV_PRESSURE_THRESHOLD
    if max_penalty is None:
        max_penalty = KV_PRESSURE_MAX_PENALTY
    if usage is None or max_penalty <= 0.0 or threshold >= 1.0 or usage <= threshold:
        return 0.0
    return min(max_penalty, ((usage - threshold) / (1.0 - threshold)) * max_penalty)


# Queue depth alone is still blind to where a conversation's KV already is, and on this
# workload that blindness is the most expensive thing the router does. Measured on
# 2026-11-18: of the requests over 300 KB, 81% belong to a conversation that comes back
# (up to 28 turns, the body growing from 722,891 to 1,229,123 bytes while its head stays
# identical), and after the load balancer went live 22 of 41 turns switched executor -
# 54%. A switch means the new executor prefills the whole context from zero: one measured
# 942,796-token turn hit 0% prefix cache on the cold peer and 99.8% on the warm one, which
# at ~1234 prefill tokens/s is about 13 minutes of GPU time thrown away per switch.
# So remember which peer served a given conversation and send it back there.
# Hash the leading instructions and first dialogue message so later turns keep the same key.
# Fall back to hashing the head of the raw body when no message prefix can be serialized.
AFFINITY_BYTES = 65536
# Affinity is abandoned when the remembered peer's queue is this much deeper than the
# shallowest, so a popular prefix cannot park every request on one executor.
AFFINITY_QUEUE_LEAD = float(os.environ.get("ROUTER_AFFINITY_QUEUE_LEAD", "5.0"))
AFFINITY_QUEUE_LEAD_HEAVY = float(os.environ.get("ROUTER_AFFINITY_QUEUE_LEAD_HEAVY", "6.0"))
AFFINITY_KV_ESCAPE_USAGE = float(os.environ.get("ROUTER_AFFINITY_KV_ESCAPE_USAGE", "0.85"))
AFFINITY_WEIGHTED_LEAD = float(os.environ.get("ROUTER_AFFINITY_WEIGHTED_LEAD", "24.0"))
AFFINITY_WEIGHTED_MIN_RAW_DEPTH = max(0.0, float(os.environ.get("ROUTER_AFFINITY_WEIGHTED_MIN_RAW_DEPTH", "2.0")))
AFFINITY_CAPACITY_MARGIN = max(0, int(os.environ.get("ROUTER_AFFINITY_CAPACITY_MARGIN", "2")))
AFFINITY_SATURATION_HEADROOM = float(os.environ.get("ROUTER_AFFINITY_SATURATION_HEADROOM", "1.0"))
AFFINITY_HEAVY_BYTES = int(os.environ.get("ROUTER_AFFINITY_HEAVY_BYTES", str(128 * 1024)))
AFFINITY_TTL_SECONDS = 3600.0
AFFINITY_MAX_ENTRIES = 16384
TEMPLATE_MIN_BYTES = int(os.environ.get("ROUTER_TEMPLATE_MIN_BYTES", "512"))
TEMPLATE_COHORT_SIZE = int(os.environ.get("ROUTER_TEMPLATE_COHORT_SIZE", "3"))
TEMPLATE_COHORT_LEAD = float(os.environ.get("ROUTER_TEMPLATE_COHORT_LEAD", "4.0"))
TEMPLATE_HEAD_CHARS = int(os.environ.get("ROUTER_TEMPLATE_HEAD_CHARS", "1024"))
_STICKY_UNSET = object()
HEAVY_REQUEST_BYTES = 256 * 1024
HEAVY_WEIGHT_STEP_BYTES = 512 * 1024
HEAVY_WEIGHT_CAP = 16.0
GIANT_REQUEST_BYTES = int(os.environ.get("ROUTER_GIANT_REQUEST_BYTES", str(400 * 1024)))
GIANT_MIN_IMAGES = int(os.environ.get("ROUTER_GIANT_MIN_IMAGES", "4"))
HEAVY_LANE_SPILL_LEAD = float(os.environ.get("ROUTER_HEAVY_LANE_SPILL_LEAD", "5.0"))
GIANT_BUSY_PENALTY = float(os.environ.get("ROUTER_GIANT_BUSY_PENALTY", "32.0"))
HEAVY_LANE_SOFT_BIAS = float(os.environ.get("ROUTER_HEAVY_LANE_SOFT_BIAS", "2.0"))


def request_extra_weight(request_bytes):
    if request_bytes <= HEAVY_REQUEST_BYTES:
        return 0.0
    return min(HEAVY_WEIGHT_CAP, request_bytes / HEAVY_WEIGHT_STEP_BYTES)


def count_request_images(body):
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list):
        return 0
    count = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") in ("image_url", "image") or isinstance(part.get("image_url"), dict):
                    count += 1
                elif part.get("type") == "tool_result" and isinstance(part.get("content"), list):
                    count += sum(1 for block in part["content"]
                                 if isinstance(block, dict) and block.get("type") == "image")
    return count


def is_giant_request(body, request_bytes=0):
    return ((GIANT_REQUEST_BYTES > 0 and request_bytes >= GIANT_REQUEST_BYTES)
            or (GIANT_MIN_IMAGES > 0 and count_request_images(body) >= GIANT_MIN_IMAGES))


def select_heavy_lane_peers(peers, configured=None):
    names = [p if isinstance(p, str) else p.name for p in peers]
    if isinstance(configured, str):
        configured = [name.strip() for name in configured.split(",")]
    if configured is not None:
        return frozenset(name for name in names if name in configured)
    if len(names) < 6:
        return frozenset()
    count = min(3, max(1, len(names) // 3))
    b_names = [name for name in names if name.endswith("b")]
    if len(b_names) >= count:
        selected = [b_names[0], *b_names[-(count - 1):]] if count >= 2 else [b_names[-1]]
    else:
        remaining = [name for name in names if name not in b_names]
        selected = b_names + remaining[-(count - len(b_names)):]
    return frozenset(selected)


def visible_output(obj):
    """这个响应里有没有调用方真能用的东西：公开正文，或者一个工具调用。
    内部思考不算 —— 全是思考的回答对调用方就是空的，而把它当成功计费正是
    EMPTY_CONTENT 要解决的事。"""
    if not isinstance(obj, dict):
        return False
    kind = obj.get("type")
    if kind in ("content_block_delta", "content_block_start"):
        part = obj.get("delta") or obj.get("content_block") or {}
        if not isinstance(part, dict):
            return False
        if part.get("type") in ("thinking", "thinking_delta", "signature_delta"):
            return False
        return bool(part.get("text") or part.get("partial_json") or part.get("name")
                    or part.get("input"))
    content = obj.get("content")
    if isinstance(content, list):
        return any(isinstance(part, dict)
                   and (part.get("type") in ("tool_use", "server_tool_use")
                        or (part.get("type") == "text" and part.get("text")))
                   for part in content)
    for choice in (obj.get("choices") or []):
        if not isinstance(choice, dict):
            continue
        part = choice.get("delta") or choice.get("message") or {}
        if not isinstance(part, dict):
            continue
        if part.get("content") or part.get("tool_calls") or part.get("function_call"):
            return True
    return False


def empty_answer_event(anthropic=False):
    """在终止符之前就地说一声：流是完整的，但里面没有调用方能用的东西（常见形态是思考把
    出字预算吃光）。200 已经在线路上，HTTP 收不回来 —— 这是剩下唯一诚实的信号。"""
    body = {"type": "error",
            "error": {"type": "api_error",
                      "message": "no usable output: the model produced only internal reasoning"}}
    prefix = b"event: error\n" if anthropic else b""
    return prefix + b"data: " + json.dumps(body).encode() + b"\n\n"


def _is_sse_ping_event(line):
    return line.startswith(b"event:") and line[6:].strip() == b"ping"


def _is_sse_ping_object(obj):
    return isinstance(obj, dict) and obj.get("type") == "ping"


def affinity_key(raw, body=None):
    """Hash a stable prefix of the caller's original messages."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if isinstance(messages, list) and messages:
        parts = []
        if body.get("system"):
            parts.append(("system", body["system"]))
        for message in messages:
            if not isinstance(message, dict):
                break
            role = message.get("role")
            parts.append((role, message.get("content")))
            if role not in ("system", "developer"):
                break
        if parts:
            try:
                blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError):
                pass
            else:
                return hashlib.sha256(blob[:AFFINITY_BYTES]).digest()
    if not raw:
        return None
    return hashlib.sha256(raw[:AFFINITY_BYTES]).digest()


def _canonical_affinity_blob(parts):
    return json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def rollout_affinity_key(body):
    """Identify a branch by the first assistant turn after its opening message."""
    messages = body.get("messages") if isinstance(body, dict) else None
    if not isinstance(messages, list):
        return None
    parts = [("system", body["system"])] if body.get("system") else []
    messages = iter(messages)
    for message in messages:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        parts.append((role, message.get("content")))
        if role not in ("system", "developer"):
            break
    for message in messages:
        if not isinstance(message, dict):
            return None
        if message.get("role") == "assistant":
            assistant = (message.get("content"), message.get("tool_calls"), message.get("function_call"))
            break
    else:
        return None
    try:
        base_blob = _canonical_affinity_blob(parts)
        assistant_blob = _canonical_affinity_blob(assistant)
    except (TypeError, ValueError):
        return None
    # Give each half an independent byte budget so a long prompt cannot hide the branch.
    base_digest = hashlib.sha256(base_blob[:AFFINITY_BYTES]).digest()
    assistant_digest = hashlib.sha256(assistant_blob[:AFFINITY_BYTES]).digest()
    return hashlib.sha256(b"rollout:v1:" + base_digest + assistant_digest).digest()


def _template_system_head(content):
    if isinstance(content, str):
        return content[:TEMPLATE_HEAD_CHARS]
    if isinstance(content, list):
        return [
            {**block, "text": block["text"][:TEMPLATE_HEAD_CHARS]}
            if isinstance(block, dict) and isinstance(block.get("text"), str) else block
            for block in content
        ]
    return content


def template_affinity_key(body):
    """Hash the tools and stable heads of the caller's leading instructions."""
    if not isinstance(body, dict):
        return None
    tools = body.get("tools")
    tools = tools if isinstance(tools, list) and tools else None
    leading_system = [body["system"]] if body.get("system") else []
    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "developer"):
                break
            leading_system.append(message.get("content"))
    if tools is None and not leading_system:
        return None
    try:
        full_size = len(_canonical_affinity_blob((tools, leading_system)))
        if TEMPLATE_MIN_BYTES > 0 and full_size < TEMPLATE_MIN_BYTES:
            return None
        head_system = [_template_system_head(content) for content in leading_system]
        head_blob = _canonical_affinity_blob((tools, head_system))
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(b"tpl:v1:" + head_blob[:AFFINITY_BYTES]).digest()


def template_cohort_peers(template_key, candidates, cohort_size):
    """Use rendezvous hashing to pick a stable set from the eligible peers."""
    if template_key is None or cohort_size <= 0 or len(candidates) <= cohort_size:
        return frozenset(peer.name for peer in candidates)

    def rank(peer):
        return hashlib.sha256(template_key + b":" + peer.name.encode("utf-8")).digest(), peer.name

    return frozenset(peer.name for peer in sorted(candidates, key=rank, reverse=True)[:cohort_size])


class Peer:
    """One Fusion stack. `drain_file` existing takes it out of rotation, which is how a
    rolling update is done: drain one, update it, undrain, then the other."""

    def __init__(self, name, openai, anthropic, drain_file=None, load_url=None, metrics_url=None,
                 anthropic_model=None):
        self.name = name
        self.openai = openai.rstrip("/")
        self.anthropic = anthropic.rstrip("/")
        self.anthropic_model = anthropic_model
        self.drain_file = drain_file
        self.load_url = load_url
        self.metrics_url = metrics_url
        self._kv_usage = None
        self._kv_at = 0.0
        self._load = None
        self._load_at = 0.0
        self._load_inflight = None
        self._health = None
        self._load_refreshing = False
        self._load_event = None
        # 本路由此刻派给这个 peer、还没回来的请求数。见 _blend()。
        self._inflight = 0
        self._inflight_extra_weight = 0.0
        self._inflight_giants = 0
        self._inflight_lock = threading.Lock()

    def set_kv_usage(self, value, now=None):
        if value is None:
            return  # A failed scrape leaves the last successful sample to expire.
        with self._inflight_lock:
            self._kv_usage = value
            self._kv_at = time.monotonic() if now is None else now

    def kv_usage(self, now=None):
        with self._inflight_lock:
            now = time.monotonic() if now is None else now
            if self._kv_usage is not None and now - self._kv_at <= KV_METRICS_STALE_MAX_SECONDS:
                return self._kv_usage
            return None

    def kv_pressure_penalty(self, now=None):
        return kv_pressure_penalty(self.kv_usage(now=now))

    def refresh_kv_usage(self):
        if not self.metrics_url:
            return None
        try:
            with urllib.request.urlopen(self.metrics_url, timeout=KV_METRICS_TIMEOUT_SECONDS) as resp:
                value = _parse_vllm_kv_usage(resp.read(512 * 1024))
            if value is not None:
                self.set_kv_usage(value)
            return value
        except Exception:
            return None

    def enter(self, extra_weight=0.0, *, is_giant=False, idle_only=False):
        with self._inflight_lock:
            # A foreground reservation (including a handoff) may have landed
            # between the background selector's snapshot and this reservation.
            if idle_only and (self._inflight or (self.load_url and self._load != 0)):
                return False
            self._inflight += 1
            self._inflight_extra_weight += extra_weight
            if is_giant:
                self._inflight_giants += 1
            if idle_only:
                return True

    def leave(self, extra_weight=0.0, *, is_giant=False):
        with self._inflight_lock:
            if self._inflight > 0:
                self._inflight -= 1
                self._inflight_extra_weight = (
                    max(0.0, self._inflight_extra_weight - extra_weight) if self._inflight else 0.0
                )
            if not self._inflight:
                self._inflight_giants = 0
            elif is_giant:
                self._inflight_giants = max(0, self._inflight_giants - 1)

    def inflight_giants(self):
        with self._inflight_lock:
            return self._inflight_giants

    def _blend(self, remote):
        """远端读数有缓存，突发时这段里能派出去几十条，
        而那张快照还写着 0。2026-12-01 02:14 的 47 秒里 381 条请求打进来，peer-a 一路
        填到 80（16 在跑 + 64 排队的上限）开始回 429，可路由有 80% 的时候读到的还是 0，
        于是继续往上堆；同一时刻 peer-b 和 peer-c 一条都没分到，160 个位子空着。
        路由自己知道派出去多少，拿它兜底，不必等 /health 追上来。
        读不到（None）时仍然返回 None —— 那是「这台的情况我不知道」，和「它很闲」不是一回事。"""
        if remote is None:
            return None, None
        with self._inflight_lock:
            if self._load_inflight is not None and self._load is not None and remote == self._load:
                # Keep the estimated external load, then count current local requests.
                external = max(0.0, remote - float(self._load_inflight))
                raw = external + float(self._inflight)
            else:
                raw = max(remote, float(self._inflight))
            return raw, raw + self._inflight_extra_weight

    def draining(self):
        return bool(self.drain_file) and os.path.exists(self.drain_file)

    def load(self):
        """Effective load, or None when the remote queue depth cannot be read."""
        return self._blend(self._remote_load())[1]

    def active_capacity(self):
        with self._inflight_lock:
            try:
                capacity = int((self._health or {}).get("max_active", 0))
            except (TypeError, ValueError, OverflowError):
                return None
            return capacity if capacity > 0 else None

    def congestion_reason(self, request_bytes=0):
        if CONGESTION_SKIP_MOA_REQUEST_BYTES > 0 and request_bytes >= CONGESTION_SKIP_MOA_REQUEST_BYTES:
            return "heavy_request_bytes=%d" % request_bytes
        with self._inflight_lock:
            if self._health is not None:
                queued = self._health["queued"]
                if queued >= CONGESTION_SKIP_MOA_QUEUED:
                    return "congestion_queued=%d" % queued
                active = max(self._health["active"], self._inflight)
                capacity = self._health["max_active"]
                if capacity > 0 and active / capacity >= CONGESTION_SKIP_MOA_ACTIVE_RATIO:
                    return "congestion_active=%d/%d" % (active, capacity)
            # The current reservation counts too: a cold giant request already has a
            # long executor prefill, so avoid a second prefill for the optional memo.
            if self._inflight_extra_weight >= CONGESTION_SKIP_MOA_HEAVY_WEIGHT:
                return "congestion_heavy_weight=%.1f" % self._inflight_extra_weight
        return ""

    def _fetch_remote_load(self):
        """Remote queue depth (in flight + queued), or None when it cannot be read.
        None is not zero: an unreadable depth means we know nothing about this peer, and
        peer_order() falls back to round-robin rather than guessing.

        Two shapes are accepted, because the useful number lives in different places:

        * the gateway's JSON `/health` - `active_requests + queued_requests`
        * vLLM's Prometheus `/metrics` - `num_requests_running + num_requests_waiting`

        Prefer the gateway. Its queue is unbounded and invisible from the engine, so an
        engine-only reading hides most of the backlog: measured 11-19 13:00, peer-d read
        as 8 from the engine while its gateway held 8 + 69. Both least-queue selection and
        the affinity escape valve then compare numbers that are off by an order of
        magnitude - peer-a sat idle while peer-d queued 69."""
        try:
            with urllib.request.urlopen(self.load_url, timeout=LOAD_TIMEOUT_SECONDS) as resp:
                body = resp.read().decode("utf-8", "replace")
            health = _parse_gateway_health(body)
            value = (float(health["active"] + health["queued"]) if health is not None
                     else _parse_vllm_load(body))
        except Exception:
            return None, None
        return health, value

    def _run_load_refresh(self, now):
        try:
            with self._inflight_lock:
                inflight_before = self._inflight
            health, value = self._fetch_remote_load()
            with self._inflight_lock:
                inflight_after = self._inflight
                self._health, self._load, self._load_at = health, value, now
                self._load_inflight = min(inflight_before, inflight_after) if value is not None else None
        finally:
            with self._inflight_lock:
                self._load_refreshing = False
                self._load_event.set()
                self._load_event = None

    def _remote_load(self):
        if not self.load_url:
            return None
        now = time.monotonic()
        with self._inflight_lock:
            age = now - self._load_at
            if self._load_at and age < LOAD_TTL_SECONDS:
                return self._load
            warm = self._load_at and age < LOAD_STALE_MAX_SECONDS
            leader = not self._load_refreshing
            if leader:
                self._load_refreshing = True
                self._load_event = threading.Event()
            wait_event = self._load_event
            if warm:
                if leader:
                    # Cold callers can also wait on this event if the cache ages
                    # past the stale limit before the background refresh finishes.
                    try:
                        threading.Thread(target=self._run_load_refresh, args=(now,),
                                         name="load-refresh", daemon=True).start()
                    except RuntimeError:
                        self._load_refreshing = False
                        self._load_event = None
                return self._load
        if leader:
            self._run_load_refresh(now)
        else:
            wait_event.wait(LOAD_TIMEOUT_SECONDS + 0.5)
        with self._inflight_lock:
            return self._load

    def __repr__(self):
        return "Peer(%s)" % self.name
LOCK = threading.Lock()


def log(**fields):
    fields = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields}
    with LOCK:
        print(json.dumps(fields, ensure_ascii=False), flush=True)


# Gateways and SDKs spell the same model several ways: an organisation prefix
# (moonshotai/kimi-k3), an OpenRouter variant suffix (:batch), a "latest" tilde,
# a context bracket (kimi-k3[1m]), new-api reasoning-effort suffixes
# (deepseek-flash-max) and @key:value modifiers. Strip those, then look up.
ORG_PREFIXES = ("moonshotai/", "z-ai/", "zhipu/", "bigmodel/", "deepseek/", "openrouter/",
                "qwen/", "alibaba/", "dashscope/", "moonshot/", "kimi/", "minimax/", "minimaxi/")
EFFORT_SUFFIXES = ("-none", "-low", "-medium", "-high", "-max")


def split_effort_suffix(name):
    """new-api puts the thinking tier in the model name: deepseek-flash-max -> ("deepseek-flash", "max")."""
    n = str(name or "")
    for suffix in EFFORT_SUFFIXES:
        if n.lower().endswith(suffix) and len(n) > len(suffix) + 2:
            return n[:-len(suffix)], suffix[1:]
    return n, None


def normalize_model_name(name):
    n = str(name or "").strip().lower().lstrip("~")
    while True:
        for prefix in ORG_PREFIXES:
            if n.startswith(prefix):
                n = n[len(prefix):]
                break
        else:
            break
    n = n.split(":", 1)[0]
    n = n.split("@", 1)[0]
    n = re.sub(r"\[[^\]]*\]$", "", n)
    n = split_effort_suffix(n)[0]
    return n.strip("-/ ")


def strip_version(path):
    """Accept /messages, /v1/messages, and the /v1/v1/messages an SDK builds from a base_url ending in /v1."""
    path = "/" + path.strip("/")
    while path == "/v1" or path.startswith("/v1/"):
        path = path[3:] or "/"
    return path


def read_thinking_policy(path):
    """Read the live switch for each Fusion generation request and health check."""
    if not path:
        return "passthrough"
    try:
        with open(os.fspath(path), "rb") as policy_file:
            data = policy_file.read(256)
    except (OSError, TypeError, ValueError):
        return "passthrough"
    for line in data.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            token = line.split(None, 1)[0].lower()
            return token if token in THINKING_POLICIES else "passthrough"
    return "passthrough"


class Over1MScavenger:
    """Independent D16 reservations. Only background callers take this lock or scrape."""

    _gauge = re.compile(r'^vllm:num_requests_(running|waiting)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?$')

    @classmethod
    def configured(cls, fusion):
        settings = dict(fusion.get("over1m_scavenger") or {})
        for suffix, field in (("BASE", "openai_base"), ("METRICS", "metrics_url"), ("MODEL", "model")):
            value = os.environ.get("ROUTER_OVER1M_SCAVENGER_" + suffix, "").strip()
            if value:
                settings[field] = value
        if not all(settings.get(field) for field in ("openai_base", "metrics_url", "model")):
            return None
        return cls(**settings)

    def __init__(self, openai_base, metrics_url, model, name="d16", max_running_green=2,
                 max_running_yellow=4, max_kv_green=0.60, max_kv_yellow=0.70):
        self.name = name
        self.openai_base = openai_base.rstrip("/")
        self.metrics_url = metrics_url
        self.model = model
        self.max_running_green, self.max_running_yellow = max_running_green, max_running_yellow
        self.max_kv_green, self.max_kv_yellow = max_kv_green, max_kv_yellow
        self._lock = threading.Lock()
        self._inflight = self._sample_inflight = 0
        self._expires = 0.0

    def _probe(self):
        try:
            with urllib.request.urlopen(self.metrics_url, timeout=KV_METRICS_TIMEOUT_SECONDS) as resp:
                data = resp.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                raise ValueError
            text = data.decode("utf-8")
            totals = {}
            kv = None
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("vllm:kv_cache_usage_perc"):
                    usage = _parse_vllm_kv_usage(line)
                    if usage is None:  # Absence is allowed; a corrupt gauge is not.
                        raise ValueError
                    kv = max(kv or 0.0, usage)
                match = self._gauge.match(line)
                if match:
                    key, sample = match.groups()
                    value = float(sample)
                    if not value.is_integer() or value < 0:
                        raise ValueError
                    totals[key] = totals.get(key, 0) + int(value)
            return dict(healthy=True, running=totals["running"], waiting=totals["waiting"], kv_usage=kv)
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            return dict(healthy=False, running=0, waiting=0, kv_usage=None)

    def enter(self, tier):
        with self._lock:
            if time.monotonic() >= self._expires:
                self._metrics = self._probe()
                self._sample_inflight = self._inflight
                self._expires = time.monotonic() + 2.0
            sample = self._metrics
            if not sample["healthy"] or sample["waiting"] != 0:
                return False
            # Keep the observed load as a floor; add new local reservations
            # immediately, before the next probe sees their running requests.
            delta = max(0, self._inflight - self._sample_inflight)
            running = max(self._inflight, sample["running"] + delta)
            limit = self.max_running_green if tier == "green" else self.max_running_yellow
            kv_limit = self.max_kv_green if tier == "green" else self.max_kv_yellow
            kv = sample["kv_usage"]
            if running >= limit or (kv is not None and kv >= kv_limit):
                return False
            self._inflight += 1
            return True

    def leave(self):
        with self._lock:
            self._inflight -= 1


class Config:
    def __init__(self, path):
        with open(path, encoding="utf-8") as config_file:
            raw = json.load(config_file)
        self.host, self.port = raw.get("listen", "127.0.0.1:18043").rsplit(":", 1)
        self.port = int(self.port)
        fusion = raw["fusion"]
        self.thinking_policy_file = (
            os.environ.get("ROUTER_THINKING_POLICY_FILE")
            or raw.get("thinking_policy_file") or fusion.get("thinking_policy_file")
            or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(path)), "..", "..", "THINKING-POLICY"))
        )
        self.fusion_openai = fusion["openai_base"].rstrip("/")
        self.fusion_anthropic = fusion["anthropic_base"].rstrip("/")
        self.fusion_model = fusion["model"]
        # One entry per Fusion stack. Without "peers" in the config this is the single
        # local stack, so an existing config behaves exactly as before.
        raw_peers = fusion.get("peers") or []
        self.fusion_peers = [Peer(p.get("name") or "peer%d" % i,
                                  p.get("openai_base") or self.fusion_openai,
                                  p.get("anthropic_base") or self.fusion_anthropic,
                                  p.get("drain_file"),
                                  p.get("load_url"),
                                  p.get("metrics_url"),
                                  p.get("anthropic_model"))
                             for i, p in enumerate(raw_peers)] or \
                            [Peer("local", self.fusion_openai, self.fusion_anthropic)]
        self._kv_poller_stop = threading.Event()
        self._kv_poller_thread = None
        self._kv_poller_lock = threading.Lock()
        heavy_lane_peers = os.environ.get("ROUTER_HEAVY_LANE_PEERS", "").strip()
        if not heavy_lane_peers:
            configured = fusion.get("heavy_lane_peers")
            heavy_lane_peers = configured if isinstance(configured, list) else None
        self.heavy_lane_peers = select_heavy_lane_peers(self.fusion_peers, heavy_lane_peers)
        self.over1m_scavenger = Over1MScavenger.configured(fusion)
        self._over1m_rotation = itertools.count()
        self.fusion_timeout = float(fusion.get("timeout_seconds", 7200))
        self.fusion_extra = fusion.get("extra_body") or {}
        # conversation key -> (peer name, when it was last seen). Ordered so the oldest
        # entry is the one evicted, and bounded so a long run cannot grow it without end.
        self._affinity = collections.OrderedDict()
        self._turn1_seeds = collections.OrderedDict()
        self._affinity_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        # Collaboration mode sent to the Gateway unless the caller chose one. "auto" skips the
        # opening panel: its guidance is merged into the leading system message, so every turn
        # of an agent loop started with different text and its 100k+ token prefix never hit the
        # prefix cache (measured 0% on every tools call). Experts still join on a stall.
        self.moa_mode = fusion.get("moa_mode")
        self.primary_timeout = float(raw.get("primary_timeout_seconds", 600))
        self.has_primary = any(
            (model.get("primary") or {}).get(protocol)
            for model in raw["models"].values() for protocol in ("base_url", "anthropic_base_url")
        )
        self.over1m_cache = Over1MCache()
        self.capture_dir = raw.get("capture_dir") or None   # full request/response capture; unset = off
        self.api_keys = [str(k) for k in raw.get("api_keys") or []]   # empty = no key check
        self.models = {}   # any accepted name -> (canonical name, model config)
        for name, model in raw["models"].items():
            for alias in [name] + list(model.get("aliases") or []):
                self.models[alias.lower()] = (name, model)
                self.models.setdefault(normalize_model_name(alias), (name, model))
        # Fusion's own names, so a caller reaching for the real product name is not told
        # the model does not exist. The entry has no "primary", so these go straight to
        # Fusion, and family "fusion" matches none of the vendor branches, so no vendor
        # translation is applied. Registering them here also lists them in /v1/models,
        # which model_rows() builds from this dict - previously the one name the service
        # actually runs was the one name missing from its own catalogue.
        # Observed 404s before this: fusion-moa-v0948-general (the Gateway's own model
        # name), fusion-moa-v0948, fusion-moa, fusion, moa.
        own = {"family": "fusion", "aliases": [], "primary": {}}
        for alias in (self.fusion_model, self.fusion_model.rsplit("-", 1)[0],
                      "fusion-moa", "fusion", "moa"):
            alias = str(alias or "")
            if not alias:
                continue
            self.models.setdefault(alias.lower(), (self.fusion_model, own))
            self.models.setdefault(normalize_model_name(alias), (self.fusion_model, own))

    @staticmethod
    def _remote_loads(pool):
        stale_before = time.monotonic() - max(LOAD_TTL_SECONDS, LOAD_STALE_MAX_SECONDS)
        cold = [i for i, p in enumerate(pool) if getattr(p, "load_url", None)
                and (not p._load_at or p._load_at <= stale_before)]
        if len(cold) > 1:
            probes = {i: _load_probe_pool.submit(pool[i]._remote_load) for i in cold}
            remotes = [None if i in probes else p._remote_load() for i, p in enumerate(pool)]
            for i, probe in probes.items():
                remotes[i] = probe.result()
        else:
            remotes = [p._remote_load() for p in pool]
        return remotes

    def _over1m_loads(self, live=None):
        if live is None:
            live = [p for p in self.fusion_peers if not p.draining()]
        rows = []
        for peer, depth in zip(live, self._remote_loads(live)):
            with peer._inflight_lock:
                health = peer._health
                if peer.load_url and depth is None and not health:
                    continue
                active = health["active"] if health else (depth or 0.0)
                rows.append((peer, max(active, peer._inflight), health["queued"] if health else 0))
        return rows

    def over1m_pool_tier(self):
        live = [p for p in self.fusion_peers if not p.draining()]
        loads = self._over1m_loads(live)
        if not loads or (any(p.load_url for p in live) and not any(p.load_url for p, _, _ in loads)):
            return "red"
        capacity = sum(p.active_capacity() or 24 for p, _, _ in loads)
        ratio = sum(active for _, active, _ in loads) / max(1.0, float(capacity))
        kv = max((p.kv_usage() or 0.0 for p in live if p.name in self.heavy_lane_peers), default=0.0)
        if any(queued > 0 for _, _, queued in loads) or ratio > 0.35 or kv >= 0.70:
            return "red"
        return "yellow" if ratio > 0.15 or kv >= 0.50 else "green"

    def reserve_over1m_bg(self, tier):
        """Never use foreground scoring, sticky state, maintenance retries or handoffs."""
        if tier not in ("green", "yellow"):
            return None
        d16 = self.over1m_scavenger
        if d16 and d16.enter("green"):
            return d16
        if tier == "green":
            idle = []
            for peer, active, queued in self._over1m_loads():
                if peer.name in self.heavy_lane_peers and active == queued == 0:
                    kv = peer.kv_usage()
                    if kv is None or kv < 0.40:
                        idle.append((kv or 0.0, peer))
            if idle:
                start = next(self._over1m_rotation) % len(idle)
                for _, peer in sorted(idle[start:] + idle[:start], key=lambda item: item[0]):
                    if not peer.draining() and peer.enter(idle_only=True):
                        return peer
        if d16 and d16.enter("yellow"):
            return d16
        return None

    def poll_kv_metrics_once(self, pool=None):
        """Refresh configured peers, reusing the poller's executor when supplied."""
        targets = [peer for peer in self.fusion_peers if peer.metrics_url]
        if pool is None:
            for peer in targets:
                peer.refresh_kv_usage()
        else:
            probes = [pool.submit(peer.refresh_kv_usage) for peer in targets]
            for probe in probes:
                probe.result()

    def start_kv_metrics_poller(self):
        target_count = sum(bool(peer.metrics_url) for peer in self.fusion_peers)
        if not (target_count and KV_METRICS_TTL_SECONDS > 0):
            return

        def poll():
            with ThreadPoolExecutor(max_workers=min(20, target_count), thread_name_prefix="kv-probe") as pool:
                while not self._kv_poller_stop.is_set():
                    self.poll_kv_metrics_once(pool)
                    self._kv_poller_stop.wait(KV_METRICS_TTL_SECONDS)

        with self._kv_poller_lock:
            if self._kv_poller_thread is not None and self._kv_poller_thread.is_alive():
                return
            self._kv_poller_stop.clear()
            self._kv_poller_thread = threading.Thread(target=poll, name="kv-metrics-poller", daemon=True)
            self._kv_poller_thread.start()

    def stop_kv_metrics_poller(self, timeout=2.0):
        with self._kv_poller_lock:
            self._kv_poller_stop.set()
            thread = self._kv_poller_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)

    def recall_peer(self, key):
        """Which peer last served this conversation, if it is still remembered."""
        if key is None:
            return None
        now = time.monotonic()
        with self._affinity_lock:
            found = self._affinity.get(key)
            if found is None:
                return None
            name, seen = found
            if now - seen > AFFINITY_TTL_SECONDS:
                del self._affinity[key]
                return None
            return name

    def remember_peer(self, key, name):
        if key is None:
            return
        now = time.monotonic()
        with self._affinity_lock:
            self._affinity.pop(key, None)
            self._affinity[key] = (name, now)
            while len(self._affinity) > AFFINITY_MAX_ENTRIES:
                self._affinity.popitem(last=False)

    def record_turn1_seed(self, base_key, name):
        if base_key is None:
            return
        with self._affinity_lock:
            self._turn1_seeds[base_key] = (name, time.monotonic())
            self._turn1_seeds.move_to_end(base_key)
            while len(self._turn1_seeds) > AFFINITY_MAX_ENTRIES:
                self._turn1_seeds.popitem(last=False)

    def claim_turn1_seed(self, base_key):
        with self._affinity_lock:
            found = self._turn1_seeds.pop(base_key, None)
            if found is not None and time.monotonic() - found[1] <= AFFINITY_TTL_SECONDS:
                return found[0]
        return None

    def _template_cohort(self, pool, template_key, sticky, is_giant):
        if (template_key is None or sticky is not None or len(pool) <= TEMPLATE_COHORT_SIZE
                or TEMPLATE_COHORT_SIZE <= 0 or TEMPLATE_COHORT_LEAD <= 0):
            return frozenset()
        size = TEMPLATE_COHORT_SIZE
        if is_giant:
            heavy = [p for p in pool if p.name in self.heavy_lane_peers]
            if heavy:
                pool = heavy
                size = min(2, max(1, size - 1))
        else:
            fast = [p for p in pool if p.name not in self.heavy_lane_peers]
            pool = fast or pool
        if len(pool) <= size:
            return frozenset()
        return template_cohort_peers(template_key, pool, size)

    def peer_order(self, key=None, *, reserve_weight=None, raw_loads=None, is_giant=False,
                   template_key=None, sticky_override=None, request_bytes=0, anthropic=False,
                   defer_affinity=False):
        """The peer that already holds this conversation's prefix first, else the
        shallowest queue. A peer whose depth cannot be read is simply sorted last;
        only when NO depth is readable does the whole pool fall back to round-robin.
        (Until 2026-12-01 a single unreadable peer dropped the entire pool to
        round-robin and rewrote every conversation's affinity with the result - at 2
        peers that fired once in 43,119 requests, at 10 peers it is five times as
        likely, and affinity is where 85-88% of the prefix-cache hits come from.)
        If every peer is drained the full list is returned anyway - a stray drain
        file must not take the service down. When reserve_weight is supplied, account
        for the first attempt before another request can select from the same loads.
        Report base loads in dispatch order, before any lane scoring adjustments."""
        live = [p for p in self.fusion_peers if not p.draining()]
        pool = live or list(self.fusion_peers)
        if not pool:
            return pool, None
        # Remote probes may block. Serialize only the local snapshots and reservation.
        remotes = self._remote_loads(pool)
        with self._dispatch_lock:
            depths, loads = zip(*(p._blend(remote) for p, remote in zip(pool, remotes)))
            if raw_loads is not None:
                raw_loads.update(zip((p.name for p in pool), depths))
            sticky = sticky_override if sticky_override is not None else self.recall_peer(key)
            cohort = self._template_cohort(pool, template_key, sticky, is_giant)
            heavy_set = self.heavy_lane_peers
            has_heavy_in_pool = any(p.name in heavy_set for p in pool)
            scores = []
            for peer, load in zip(pool, loads):
                score = load
                if load is not None:
                    if is_giant:
                        if has_heavy_in_pool and peer.name not in heavy_set:
                            score += HEAVY_LANE_SPILL_LEAD
                    elif peer.inflight_giants() > 0:
                        score += GIANT_BUSY_PENALTY
                    elif peer.name in heavy_set:
                        # Use an idle alias before stacking a second short Messages
                        # request on a busy gateway. Keep the full busy-lane penalty.
                        idle_alias = anthropic and peer.anthropic_model and load == 0
                        score += min(0.5, HEAVY_LANE_SOFT_BIAS) if idle_alias else HEAVY_LANE_SOFT_BIAS
                    if cohort and peer.name not in cohort:
                        score += TEMPLATE_COHORT_LEAD
                    score += peer.kv_pressure_penalty()
                scores.append(score)
            sticky_lead = (AFFINITY_QUEUE_LEAD_HEAVY
                           if request_bytes >= AFFINITY_HEAVY_BYTES else AFFINITY_QUEUE_LEAD)
            order = (self._order_by_load(pool, scores, key, sticky=sticky, cohort=cohort,
                                         raw_depths=depths, weighted_loads=loads,
                                         sticky_lead=sticky_lead)
                     if len(pool) > 1 else [0])
            chosen = [pool[i] for i in order]
            if reserve_weight is not None:
                chosen[0].enter(reserve_weight, is_giant=is_giant)
            if not defer_affinity:
                # Standalone callers preserve their existing selection-only contract.
                self.remember_peer(key, chosen[0].name)
        return chosen, [loads[i] for i in order] if len(pool) > 1 or raw_loads is not None else None

    def _order_by_load(self, pool, loads, key, *, sticky=_STICKY_UNSET, cohort=(),
                       raw_depths=None, weighted_loads=None, sticky_lead=None):
        turn = next(_peer_turn)
        groups = {}
        for index, depth in enumerate(loads):
            outside_cohort = bool(cohort) and depth is not None and pool[index].name not in cohort
            groups.setdefault((depth, outside_cohort), []).append(index)
        order = []
        for group in sorted(groups, key=lambda g: (float("inf") if g[0] is None else g[0], g[1])):
            members = groups[group]
            start = turn % len(members)
            order.extend(members[start:] + members[:start])
        if sticky is _STICKY_UNSET:
            sticky = self.recall_peer(key)
        if sticky is not None:
            lead = AFFINITY_QUEUE_LEAD if sticky_lead is None else sticky_lead
            # Evaluate queue and capacity limits using raw depth before scoring penalties.
            metric = raw_depths if raw_depths is not None else loads
            readable = [m for m in metric if m is not None]
            best = min(readable) if readable else None
            for position, index in enumerate(order):
                if pool[index].name != sticky:
                    continue
                depth = metric[index]
                if depth is None:
                    break
                sticky_kv = pool[index].kv_usage()
                if sticky_kv is not None and sticky_kv >= AFFINITY_KV_ESCAPE_USAGE:
                    for candidate in order:
                        if candidate == index or metric[candidate] is None:
                            continue
                        candidate_kv = pool[candidate].kv_usage()
                        if (candidate_kv is None or candidate_kv < AFFINITY_KV_ESCAPE_USAGE
                                or round(sticky_kv - candidate_kv, 12) >= 0.05):
                            # Leave dispatch order to the scores, which already include KV pressure.
                            return order
                if (weighted_loads is not None and AFFINITY_WEIGHTED_LEAD > 0
                        and weighted_loads[index] is not None
                        and depth >= AFFINITY_WEIGHTED_MIN_RAW_DEPTH):
                    sticky_in_heavy = pool[index].name in self.heavy_lane_peers
                    same_lane_weights = [
                        weighted_loads[candidate]
                        for candidate in order
                        if candidate != index
                        and weighted_loads[candidate] is not None
                        and metric[candidate] is not None
                        and (pool[candidate].name in self.heavy_lane_peers) == sticky_in_heavy
                    ]
                    if not same_lane_weights:
                        same_lane_weights = [
                            weighted_loads[candidate]
                            for candidate in order
                            if candidate != index
                            and weighted_loads[candidate] is not None
                            and metric[candidate] is not None
                        ]
                    if (same_lane_weights
                            and weighted_loads[index] - min(same_lane_weights) >= AFFINITY_WEIGHTED_LEAD):
                        # Prefer a lighter sibling, or compare across the pool when none is readable.
                        return order
                capacity = pool[index].active_capacity()
                if (capacity is not None and depth >= max(1, capacity - AFFINITY_CAPACITY_MARGIN)
                        and best < depth
                        and best + AFFINITY_SATURATION_HEADROOM <= capacity):
                    # Lane and cache penalties can rank the full peer first even
                    # when another gateway can admit the request immediately.
                    position = next(pos for pos, candidate in enumerate(order)
                                    if metric[candidate] == best)
                elif depth > best + lead:
                    break
                order.insert(0, order.pop(position))
                break
        return order

    def lookup(self, name):
        raw = str(name or "")
        tail = normalize_model_name(raw.rsplit("/", 1)[-1])
        for candidate in (raw.lower(), normalize_model_name(raw), tail):
            found = self.models.get(candidate)
            if found:
                return found
        sep_norm = re.sub(r"[\s_]+", "-", tail)
        sep_norm = re.sub(r"-{2,}", "-", sep_norm).strip("-")
        date_stripped = re.sub(r"-(?:20\d{2}-?\d{2}-?\d{2}|\d{4})$", "", sep_norm)
        for candidate in dict.fromkeys((sep_norm, date_stripped)):
            found = self.models.get(candidate)
            if found:
                return found
        return None


def connect(base, path, timeout, connect_timeout=10):
    parts = urlsplit(base)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.hostname, parts.port or (443 if parts.scheme == "https" else 80), timeout=connect_timeout)
    try:
        conn.connect()
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except (AttributeError, OSError):
            pass
        conn.sock.settimeout(timeout)
        return conn, (parts.path.rstrip("/") + path)
    except BaseException:
        try:
            conn.close()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------- request translation


def _thinking_effort(value):
    return value.strip().lower() if isinstance(value, str) else ""


def _parsed_template_kwargs(body):
    value = body.get("chat_template_kwargs")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _thinking_explicitly_off(body, kwargs=None):
    if kwargs is None:
        kwargs = _parsed_template_kwargs(body) or {}
    thinking = body.get("thinking")
    return (body.get("enable_thinking") is False
            or kwargs.get("enable_thinking") is False
            or (isinstance(thinking, dict) and thinking.get("type") == "disabled")
            or _thinking_effort(body.get("reasoning_effort")) in _THINKING_OFF_EFFORTS)


def _budget_effort(budget):
    if type(budget) is int and budget > 0:
        return "low" if budget <= 2048 else ("medium" if budget <= 16384 else "high")
    return None


def _reasoning_controls(reasoning):
    """Return explicit OpenRouter thinking intent and an optional effort tier."""
    if not isinstance(reasoning, dict):
        return None, None
    effort = _thinking_effort(reasoning.get("effort"))
    if reasoning.get("enabled") is False or effort == "none":
        return False, None
    if effort not in ("low", "medium", "high", "max"):
        effort = _budget_effort(reasoning.get("max_tokens"))
    if effort or reasoning.get("enabled") is True:
        return True, effort
    return None, None


def caller_asked_thinking(body, effort=None):
    """Check caller intent before translation adds defaults or drops vendor fields."""
    effort = _thinking_effort(effort)
    kwargs = _parsed_template_kwargs(body) or {}
    if effort in _THINKING_OFF_EFFORTS or _thinking_explicitly_off(body, kwargs):
        return False
    enabled, _ = _reasoning_controls(body.get("reasoning"))
    if enabled is not None:
        return enabled
    thinking = body.get("thinking")
    template_effort = _thinking_effort(kwargs.get("reasoning_effort"))
    return ((isinstance(thinking, dict) and thinking.get("type") not in (None, "disabled"))
            or body.get("enable_thinking") is True
            or kwargs.get("enable_thinking") is True
            or (bool(template_effort) and template_effort not in _THINKING_OFF_EFFORTS)
            or bool(_thinking_effort(body.get("reasoning_effort")))
            or bool(effort))


def apply_thinking_policy(fusion_body, policy, *, asked_thinking=False):
    """Apply the switch to a translated Fusion request and report whether it changed."""
    if policy == "passthrough":
        return False
    explicitly_off = _thinking_explicitly_off(fusion_body)
    if policy == "default-off" and (asked_thinking or explicitly_off):
        return False
    if policy == "default-off-cap-low":
        policy = "cap-low" if asked_thinking and not explicitly_off else "force-off"
    kwargs = fusion_body.get("chat_template_kwargs")
    if policy in ("default-off", "force-off"):
        kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
        changed = kwargs.get("enable_thinking") is not False or "reasoning_effort" in kwargs
        kwargs["enable_thinking"] = False
        kwargs.pop("reasoning_effort", None)
        fusion_body["chat_template_kwargs"] = kwargs
        for key in ("reasoning_effort", "thinking", "enable_thinking", "thinking_token_budget"):
            if key in fusion_body:
                del fusion_body[key]
                changed = True
        return changed
    if explicitly_off or policy not in _THINKING_CAPS:
        return False

    target, budget_limit = _THINKING_CAPS[policy]
    tiers = _HIGH_THINKING_EFFORTS | {"medium"} if policy == "cap-low" else _HIGH_THINKING_EFFORTS
    effort = _thinking_effort(fusion_body.get("reasoning_effort"))
    kw_effort = _thinking_effort(kwargs.get("reasoning_effort")) if isinstance(kwargs, dict) else ""
    # Qwen4 only accepts xhigh/high/low/off (never "minimal" or "medium").
    if effort == "minimal":
        fusion_body["reasoning_effort"] = "low"
        effort = "low"
    if kw_effort == "minimal" and isinstance(kwargs, dict):
        kwargs = dict(kwargs, reasoning_effort="low")
        fusion_body["chat_template_kwargs"] = kwargs
        kw_effort = "low"
    changed = effort in tiers or (policy == "cap-low" and effort != "low")
    if changed:
        fusion_body["reasoning_effort"] = target
    if kw_effort in tiers or (policy == "cap-low" and isinstance(kwargs, dict) and kwargs.get("enable_thinking") is True and kw_effort != target):
        fusion_body["chat_template_kwargs"] = dict(kwargs if isinstance(kwargs, dict) else {}, reasoning_effort=target)
        changed = True
    # Hard thinking token cap (vLLM 0.32 native thinking_token_budget; shim enforces & protects 27B)
    cur_tb = fusion_body.get("thinking_token_budget")
    eff_budget = budget_limit
    for mk in ("max_tokens", "max_completion_tokens"):
        mv = fusion_body.get(mk)
        if type(mv) is int and mv > 0:
            eff_budget = min(eff_budget, max(1, mv // 2))
            break
    if not (isinstance(cur_tb, int) and 0 < cur_tb <= eff_budget):
        fusion_body["thinking_token_budget"] = eff_budget
        changed = True
    thinking = fusion_body.get("thinking")
    if isinstance(thinking, dict):
        updates = {}
        if _thinking_effort(thinking.get("effort")) in tiers:
            updates["effort"] = target
        budget = thinking.get("budget_tokens")
        if isinstance(budget, int) and budget > budget_limit:
            updates["budget_tokens"] = budget_limit
        if updates:
            fusion_body["thinking"] = dict(thinking, **updates)
            changed = True
    return changed


def coerce_template_kwargs(body):
    """new-api forwards chat_template_kwargs as a JSON string. Parse it back when we can and
    drop it when we cannot — dict() on a string used to raise and drop the connection, and
    passing the string through would only earn a 400 from the gateway.
    """
    value = body.get("chat_template_kwargs")
    if value is None or isinstance(value, dict):
        return
    parsed = _parsed_template_kwargs(body)
    if parsed is None:
        body.pop("chat_template_kwargs", None)
    else:
        body["chat_template_kwargs"] = parsed


def set_thinking(body, family, thinking):
    """Translate vendor thinking controls to Fusion's template kwargs."""
    if not isinstance(thinking, dict):
        return
    if family in ("glm", "deepseek", "qwen", "minimax"):
        kwargs = dict(body["chat_template_kwargs"]) if isinstance(body.get("chat_template_kwargs"), dict) else {}
        kwargs["enable_thinking"] = thinking.get("type") != "disabled"
        body["chat_template_kwargs"] = kwargs
        effort = _budget_effort(thinking.get("budget_tokens"))
        if effort:
            body.setdefault("reasoning_effort", effort)
    elif thinking.get("type") != "disabled":
        body["thinking"] = thinking   # K3 always thinks; only a disabling switch is dropped


def _resolve_image_url(url):
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
            return None
        port = parts.port
        if port is None:
            port = 443 if parts.scheme == "https" else 80
        addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
        for _, _, _, _, address in addresses:
            ip = ipaddress.ip_address(address[0])
            ip = getattr(ip, "ipv4_mapped", None) or ip
            if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                    or ip.is_reserved or ip.is_unspecified or not ip.is_global):
                return None
    except (OSError, ValueError):
        return None
    if addresses:
        return parts, port, [(family, address) for family, _, _, _, address in addresses]


def _is_public_url(url):
    return _resolve_image_url(url) is not None


class _ImageDeadline:
    def __init__(self, expires):
        self.expires = expires
        self._lock = threading.Lock()
        self._socket = None

    def remaining(self):
        remaining = self.expires - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("image fetch deadline exceeded")
        return remaining

    def watch(self, sock):
        with self._lock:
            sock.settimeout(self.remaining())
            self._socket = sock

    def interrupt(self):
        with self._lock:
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


class _PinnedImageConnection:
    def __init__(self, hostname, port, address, deadline):
        super().__init__(hostname, port, timeout=deadline.remaining())
        self._address = address
        self._deadline = deadline

    def _connect_pinned(self):
        family, address = self._address
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            self._deadline.watch(sock)
            sock.connect(address)
            return sock
        except BaseException:
            sock.close()
            raise


class _PinnedImageHTTPConnection(_PinnedImageConnection, http.client.HTTPConnection):
    def connect(self):
        self.sock = self._connect_pinned()


class _PinnedImageHTTPSConnection(_PinnedImageConnection, http.client.HTTPSConnection):
    def connect(self):
        sock = self._connect_pinned()
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host,
                                                  do_handshake_on_connect=False)
        except BaseException:
            sock.close()
            raise
        try:
            self._deadline.watch(self.sock)
            self.sock.do_handshake()
        except BaseException:
            self.close()
            raise


def _connect_image(parts, port, addresses, deadline):
    cls = _PinnedImageHTTPSConnection if parts.scheme == "https" else _PinnedImageHTTPConnection
    for index, address in enumerate(addresses):
        conn = cls(parts.hostname, port, address, deadline)
        try:
            conn.connect()
            return conn
        except OSError:
            conn.close()
            if index == len(addresses) - 1:
                raise


def _download_image(url, deadline):
    for redirects in range(4):
        deadline.remaining()
        resolved = _resolve_image_url(url)
        if resolved is None:
            return None
        parts, port, addresses = resolved
        conn = _connect_image(parts, port, addresses, deadline)
        try:
            sock = conn.sock
            sock.settimeout(deadline.remaining())
            path = parts.path or "/"
            if parts.query:
                path += "?" + parts.query
            conn.request("GET", path)
            sock.settimeout(deadline.remaining())
            with conn.getresponse() as resp:
                if resp.status in (301, 302, 303, 307, 308):
                    location = resp.getheader("Location")
                    if not location or redirects == 3:
                        return None
                    url = urljoin(url, location)
                    continue
                if not 200 <= resp.status < 300:
                    return None
                data = bytearray()
                while len(data) <= MAX_IMAGE_BYTES:
                    sock.settimeout(deadline.remaining())
                    chunk = resp.read1(min(64 * 1024, MAX_IMAGE_BYTES + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
        finally:
            conn.close()
        if len(data) > MAX_IMAGE_BYTES:
            return None
        kind = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg" if data.startswith(b"\xff\xd8\xff") else None
        if kind:
            return "data:%s;base64,%s" % (kind, base64.b64encode(data).decode())
        return None


def _cache_image(url, found):
    size = len(url) + len(found)
    can_cache = (IMAGE_CACHE_MAX_ENTRIES > 0 and IMAGE_CACHE_TTL_SECONDS > 0
                 and size <= IMAGE_CACHE_MAX_BYTES)
    if can_cache and not url.isascii():
        size = len(url.encode("utf-8", "surrogatepass")) + len(found)
    with IMAGE_CACHE_LOCK:
        IMAGE_NEG_CACHE.pop(url, None)
        if not can_cache or size > IMAGE_CACHE_MAX_BYTES:
            return
        now = time.monotonic()
        IMAGE_CACHE.pop(url, None)
        for key, (expires, _, _) in list(IMAGE_CACHE.items()):
            if now >= expires:
                IMAGE_CACHE.pop(key)
        total_bytes = sum(entry[2] for entry in IMAGE_CACHE.values())
        while len(IMAGE_CACHE) >= IMAGE_CACHE_MAX_ENTRIES or total_bytes + size > IMAGE_CACHE_MAX_BYTES:
            _, (_, _, evicted_size) = IMAGE_CACHE.popitem(last=False)
            total_bytes -= evicted_size
        IMAGE_CACHE[url] = now + IMAGE_CACHE_TTL_SECONDS, found, size


def _cache_image_failure(url):
    if IMAGE_NEG_CACHE_MAX_ENTRIES <= 0 or IMAGE_NEG_CACHE_TTL_SECONDS <= 0:
        return
    with IMAGE_CACHE_LOCK:
        now = time.monotonic()
        for key, expires in list(IMAGE_NEG_CACHE.items()):
            if now >= expires:
                IMAGE_NEG_CACHE.pop(key)
        IMAGE_NEG_CACHE.pop(url, None)
        while len(IMAGE_NEG_CACHE) >= IMAGE_NEG_CACHE_MAX_ENTRIES:
            IMAGE_NEG_CACHE.popitem(last=False)
        IMAGE_NEG_CACHE[url] = now + IMAGE_NEG_CACHE_TTL_SECONDS


def fetch_image(url, deadline=None):
    """HTTP(S) image -> data URL, or None if unavailable, blocked, or unsupported."""
    now = time.monotonic()
    if deadline is None:
        deadline = now + IMAGE_FETCH_REQUEST_BUDGET_SECONDS
    with IMAGE_CACHE_LOCK:
        cached = IMAGE_CACHE.get(url)
        if cached is not None:
            expires, found, _ = cached
            if now < expires:
                IMAGE_CACHE.move_to_end(url)
                return found
            IMAGE_CACHE.pop(url)
        neg_expires = IMAGE_NEG_CACHE.get(url) if IMAGE_NEG_CACHE_TTL_SECONDS > 0 else None
        if neg_expires is not None:
            if now < neg_expires:
                IMAGE_NEG_CACHE.move_to_end(url)
                return None
            IMAGE_NEG_CACHE.pop(url)
    if now >= deadline or not _image_fetch_slots.acquire(blocking=False):
        return None

    # DNS resolution and HTTP parsing can outlast a socket timeout. Bound both the
    # caller's wait and the number of workers left behind by a timed-out fetch.
    per_url_deadline = (now + IMAGE_FETCH_PER_URL_TIMEOUT_SECONDS
                        if IMAGE_FETCH_PER_URL_TIMEOUT_SECONDS > 0 else deadline)
    attempt_deadline = min(deadline, per_url_deadline)
    finished = threading.Event()
    operation = _ImageDeadline(attempt_deadline)
    result = None

    def download():
        nonlocal result
        try:
            result = _download_image(url, operation)
        except Exception as exc:
            log(event="image_fetch_failed", error=repr(exc)[:200])
        finally:
            _image_fetch_slots.release()
            finished.set()

    try:
        threading.Thread(target=download, name="image-fetch", daemon=True).start()
    except RuntimeError:
        _image_fetch_slots.release()
        return None
    finished.wait(max(0.0, attempt_deadline - time.monotonic()))
    if not finished.is_set() or (result is None and time.monotonic() >= attempt_deadline):
        operation.interrupt()
        _cache_image_failure(url)
        return None
    if result is not None:
        _cache_image(url, result)
        return result
    _cache_image_failure(url)
    return None


def inline_images(messages):
    deadline = time.monotonic() + IMAGE_FETCH_REQUEST_BUDGET_SECONDS
    failed = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("image_url"), dict):
                image = {k: v for k, v in part["image_url"].items() if k in IMAGE_KEYS}
                url = image.get("url")
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    found = fetch_image(url, deadline=deadline) if time.monotonic() < deadline else None
                    if found is None:
                        failed += 1
                    else:
                        image["url"] = found
                part = dict(part, image_url=image)
            parts.append(part)
        message["content"] = parts
    return failed


def set_served_as(body, family, served_as):
    """Tell the Gateway which name the caller used, so its answer matches the name in the
    response. Only for the vendor names: a caller who asked for Fusion by its own name
    (family "fusion") still gets the Fusion identity."""
    if family == "fusion" or not isinstance(served_as, str) or not served_as:
        return
    name = served_as if family == "qwen" else served_as.strip()
    punctuation = "-._:/ []"
    if not name.strip() or len(name) > 64 or not all(c.isalnum() or c in punctuation for c in name):
        return
    metadata = dict(body["metadata"]) if isinstance(body.get("metadata"), dict) else {}
    metadata["served_as"] = name
    body["metadata"] = metadata


def caller_explicit_moa(body):
    metadata = body.get("metadata")
    metadata_moa = metadata.get("moa") if isinstance(metadata, dict) else None
    return any(isinstance(moa, dict) and ("enabled" in moa or moa.get("mode") in ("always", "panel_once"))
               for moa in (body.get("moa"), metadata_moa))


def disable_moa(body):
    metadata = body.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata_moa = metadata.get("moa")
    metadata["moa"] = dict(metadata_moa, enabled=False) if isinstance(metadata_moa, dict) else {"enabled": False}
    attempt_body = dict(body, metadata=metadata)
    if isinstance(body.get("moa"), dict):
        # The gateway merges top-level controls last.
        attempt_body["moa"] = dict(body["moa"], enabled=False)
    return attempt_body


def apply_effort_suffix(body, family, effort):
    if effort == "none":
        # new-api's "-none" suffix means no reasoning at all, and no vendor takes "none" as an
        # effort value. K3 cannot stop thinking, so there it only lowers the effort.
        if family == "kimi":
            body.setdefault("reasoning_effort", "low")
        else:
            kwargs = dict(body["chat_template_kwargs"]) if isinstance(body.get("chat_template_kwargs"), dict) else {}
            kwargs.setdefault("enable_thinking", False)
            body["chat_template_kwargs"] = kwargs
    elif effort:
        body.setdefault("reasoning_effort", effort)


def _strip_vendor_fields(body, *, anthropic=False):
    limit = body.get("tokens_to_generate")
    if type(limit) is int and limit > 0 and (anthropic or "max_completion_tokens" not in body):
        body.setdefault("max_tokens", limit)
    for key in VENDOR_ONLY_FIELDS:
        body.pop(key, None)


def _apply_reasoning(body):
    enabled, effort = _reasoning_controls(body.pop("reasoning", None))
    if enabled is None:
        return
    kwargs = dict(body.get("chat_template_kwargs") or {})
    if enabled:
        kwargs.setdefault("enable_thinking", True)
    else:
        kwargs["enable_thinking"] = False
    body["chat_template_kwargs"] = kwargs
    if effort:
        body.setdefault("reasoning_effort", effort)


def _openai_message(message):
    if not isinstance(message, dict):
        return message
    clean = {k: v for k, v in message.items() if k not in VENDOR_ONLY_MESSAGE_FIELDS}
    details = message.get("reasoning_details")
    if (message.get("role") == "assistant" and not message.get("reasoning_content")
            and isinstance(details, list)):
        parts = []
        for item in details:
            if isinstance(item, dict):
                text = item.get("text")
                if not isinstance(text, str) or not text:
                    text = item.get("summary")
                if isinstance(text, str):
                    parts.append(text)
        if any(parts):
            clean["reasoning_content"] = "".join(parts)
    return clean


def _anthropic_message(message):
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or not isinstance(message.get("content"), list)):
        return message
    blocks = [block for block in message["content"]
              if not isinstance(block, dict) or block.get("type") != "redacted_thinking"]
    return dict(message, content=blocks or [{"type": "text", "text": ""}])


def to_fusion_openai(body, family, config, effort=None, *, preserve_instructions=False):
    body = dict(body)
    served_as = body.get("model")
    body["model"] = config.fusion_model
    set_served_as(body, family, served_as)
    coerce_template_kwargs(body)
    if family in ("qwen", "minimax", "kimi") and effort is None:
        effort = split_effort_suffix(served_as)[1]
    if family == "glm" and body.get("do_sample") is False:
        body["temperature"] = 0   # GLM do_sample=false means greedy decoding
    _strip_vendor_fields(body)
    mct = body.pop("max_completion_tokens", None)
    if isinstance(mct, int) and not isinstance(mct, bool):
        body["max_tokens"] = mct   # OpenAI and vLLM let max_completion_tokens win over max_tokens
    asked_thinking = caller_asked_thinking(body, effort)
    apply_effort_suffix(body, family, effort)
    if isinstance(body.get("messages"), list):
        messages = body["messages"]
        last = messages[-1] if messages else None
        # Moonshot "partial" / DeepSeek "prefix": the trailing assistant message is a prefix to
        # continue, not a finished turn. Dropping the flag silently turned it into a new turn.
        if (isinstance(last, dict) and last.get("role") == "assistant"
                and (last.get("partial") or last.get("prefix"))):
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        body["messages"] = [_openai_message(m) for m in messages]
        # D12's chat template refuses a system message anywhere but first ("System message must
        # be at the beginning." -> 400). The Gateway delivers that 400 inside an already-200 SSE
        # stream, so the caller sees a 200 with no content and no reason. Agent frameworks inject
        # reminders mid-conversation and every vendor this router stands in for accepts them, so
        # a later system message keeps its text and its place and becomes a user message.
        for index, message in enumerate(body["messages"]):
            if not preserve_instructions and index and isinstance(message, dict) and message.get("role") == "system":
                message["role"] = "user"
    thinking = body.pop("thinking", None)
    if family == "kimi":
        if KIMI_DEFAULT_REPETITION_PENALTY > 0:
            body.setdefault("repetition_penalty", KIMI_DEFAULT_REPETITION_PENALTY)
        if isinstance(body.get("chat_template_kwargs"), dict):
            kwargs = dict(body["chat_template_kwargs"])
            for key in ("enable_thinking", "thinking"):
                if kwargs.get(key) is False:
                    kwargs.pop(key)
            body["chat_template_kwargs"] = kwargs
        if body.get("enable_thinking") is False:
            body.pop("enable_thinking")
    set_thinking(body, family, thinking)
    _apply_reasoning(body)
    if body.get("continue_final_message") and not (
            isinstance(thinking, dict) and thinking.get("type") not in (None, "disabled")):
        # Continuing a prefix with thinking on puts the continuation in reasoning_content and
        # leaves content empty, because the prompt resumes inside D12's <think> block. Callers
        # using partial/prefix want the text itself, so thinking goes off unless they asked for it.
        kwargs = dict(body["chat_template_kwargs"]) if isinstance(body.get("chat_template_kwargs"), dict) else {}
        kwargs["enable_thinking"] = False
        body["chat_template_kwargs"] = kwargs
    return finish_fusion_request(body, config, asked_thinking)


def finish_fusion_request(body, config, asked_thinking):
    if getattr(config, "moa_mode", None):
        metadata = dict(body["metadata"]) if isinstance(body.get("metadata"), dict) else {}
        moa = dict(metadata["moa"]) if isinstance(metadata.get("moa"), dict) else {}
        if "mode" not in moa and "enabled" not in moa:   # the caller's own choice wins
            moa["mode"] = config.moa_mode
            metadata["moa"] = moa
            body["metadata"] = metadata
    limit = body.get("max_tokens")
    if isinstance(limit, int) and 0 < limit < SMALL_BUDGET_TOKENS and not asked_thinking:
        kwargs = dict(body["chat_template_kwargs"]) if isinstance(body.get("chat_template_kwargs"), dict) else {}
        kwargs["enable_thinking"] = False
        body["chat_template_kwargs"] = kwargs
    for key, value in config.fusion_extra.items():
        body.setdefault(key, value)
    return body


def to_fusion_anthropic(body, family, config, effort=None):
    body = dict(body)
    served_as = body.get("model")
    body["model"] = config.fusion_model
    set_served_as(body, family, served_as)
    coerce_template_kwargs(body)
    if effort is None:
        effort = split_effort_suffix(served_as)[1]
    asked_thinking = caller_asked_thinking(body, effort)
    apply_effort_suffix(body, family, effort)
    _strip_vendor_fields(body, anthropic=True)
    if isinstance(body.get("messages"), list):
        body["messages"] = [_anthropic_message(m) for m in body["messages"]]
    if family == "kimi" and KIMI_DEFAULT_REPETITION_PENALTY > 0:
        body.setdefault("repetition_penalty", KIMI_DEFAULT_REPETITION_PENALTY)
    set_thinking(body, family, body.pop("thinking", None))
    _apply_reasoning(body)
    return finish_fusion_request(body, config, asked_thinking)


# --------------------------------------------------------------- response translation

def fix_usage(usage, family):
    if not isinstance(usage, dict):
        return usage
    prompt = usage.get("prompt_tokens") or 0
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    cached = details.get("cached_tokens") or 0
    usage["prompt_tokens_details"] = {**details, "cached_tokens": cached}
    if family == "deepseek":
        usage["prompt_cache_hit_tokens"] = cached
        usage["prompt_cache_miss_tokens"] = max(prompt - cached, 0)
    elif family == "kimi":
        usage["cached_tokens"] = cached
    return usage


def fix_openai_object(obj, requested, family, request_id=None):
    if isinstance(obj, dict):
        if "model" in obj:
            obj["model"] = requested
        if obj.get("usage"):
            obj["usage"] = fix_usage(obj["usage"], family)
        if family == "glm" and obj.get("id"):
            obj.setdefault("request_id", request_id or obj["id"])   # GLM always returns one
    return obj


def fix_anthropic_object(obj, requested, family=None):
    if isinstance(obj, dict):
        if "model" in obj:
            obj["model"] = requested
        if isinstance(obj.get("message"), dict) and "model" in obj["message"]:
            obj["message"]["model"] = requested
        # Only augment input usage. An output-only message_delta must not reset cache hits.
        usage = _extract_usage(obj)
        if family in ("kimi", "minimax") and usage and any(
                key in usage for key in ("input_tokens", "cache_read_input_tokens", "prompt_tokens_details")):
            details = usage.get("prompt_tokens_details")
            if not isinstance(details, dict):
                details = {}
            usage["prompt_tokens_details"] = {"cached_tokens": usage.get("cache_read_input_tokens", 0), **details}
            fix_usage(usage, family)
    return obj


def _extract_finish_reason(obj):
    if not isinstance(obj, dict):
        return None
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in reversed(choices):
            reason = choice.get("finish_reason") if isinstance(choice, dict) else None
            if isinstance(reason, str) and reason:
                return reason
        return None
    reason = obj.get("stop_reason")
    if isinstance(reason, str) and reason:
        return reason
    delta = obj.get("delta")
    reason = delta.get("stop_reason") if isinstance(delta, dict) else None
    return reason if isinstance(reason, str) and reason else None


def _extract_usage(obj):
    if not isinstance(obj, dict):
        return None
    usage = obj.get("usage")
    if isinstance(usage, dict):
        return usage
    message = obj.get("message")
    if obj.get("type") == "message_start" and isinstance(message, dict):
        usage = message.get("usage")
        if isinstance(usage, dict):
            return usage
    return None


def _is_usage_only_openai_chunk(obj):
    return (isinstance(obj, dict) and isinstance(obj.get("usage"), dict)
            and obj.get("error") is None and not obj.get("choices")
            and obj.get("object") != "error")


# ------------------------------------------------------------------------- handler

# --------------------------------------------------------------- full capture for later review

# 录制开关。两个标记文件，每条请求 stat 一次，想开想关直接 touch / rm，不用重启路由：
#   <capture_dir>/CAPTURE-OFF        一个字节都不录
#   <capture_dir>/CAPTURE-NO-BODIES  只录 meta.json + response.http，跳过两份请求体
# 2026-11-25 实测：request.json + fusion.json 占当天录制量的 97 G / 98 G，
# 而 meta.json 24 M + response.http 515 M 已经够做状态、耗时、token、落点的全部统计。
def capture_level(root):
    try:
        if os.path.exists(os.path.join(root, "CAPTURE-OFF")):
            return 0
        if os.path.exists(os.path.join(root, "CAPTURE-NO-BODIES")):
            return 1
    except OSError:
        pass
    return 2


class CaptureWriter:
    """One writer for all captures. Account for the active write until it closes."""

    def __init__(self):
        self._ready = threading.Condition()
        self._tasks = collections.deque()
        self.queued_bytes = 0
        self._writing = False
        self._report_full = False
        self._thread = None

    def enqueue(self, folder, path, data):
        size = len(data) if isinstance(data, bytes) else sum(map(len, data))
        limit = CAPTURE_QUEUE_MAX_BYTES
        if size < 1024 * 1024 and path.endswith((".meta.json", ".response.http")):
            # Reserve a little headroom for the dashboard when large bodies fill the budget.
            limit += min(limit, 1024 * 1024)
        with self._ready:
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="capture-writer", daemon=True)
                try:
                    thread.start()
                except RuntimeError:
                    return False
                self._thread = thread
            if (len(self._tasks) >= CAPTURE_QUEUE_MAX_ITEMS
                    or (self.queued_bytes > 0 and self.queued_bytes + size > limit)):
                self._report_full = True
                self._ready.notify_all()
                return False
            self._tasks.append((folder, path, data, size))
            self.queued_bytes += size
            self._ready.notify_all()
            return True

    def flush(self, timeout=5.0):
        with self._ready:
            return self._ready.wait_for(lambda: not self._tasks and not self._writing, timeout)

    def _run(self):
        last_folder = None
        last_full_log = float("-inf")
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._tasks or self._report_full)
                report_full = self._report_full
                self._report_full = False
                self._writing = bool(self._tasks)
                if self._writing:
                    folder, path, data, size = self._tasks.popleft()
            if report_full:
                now = time.monotonic()
                if now - last_full_log >= 10:
                    last_full_log = now
                    try:
                        log(event="capture_queue_full")
                    except OSError:
                        pass
            if not self._writing:
                continue
            try:
                if folder != last_folder:
                    os.makedirs(folder, exist_ok=True)
                    last_folder = folder
                with open(path, "wb") as output:
                    if isinstance(data, bytes):
                        output.write(data)
                    else:
                        output.writelines(data)
            except OSError as exc:
                last_folder = None
                try:
                    log(event="capture_error", error=repr(exc)[:200])
                except OSError:
                    pass
            finally:
                del data
                with self._ready:
                    self.queued_bytes -= size
                    self._writing = False
                    self._ready.notify_all()


_capture_writer = CaptureWriter()


def flush_captures(timeout=5.0):
    return _capture_writer.flush(timeout)


class Capture:
    """Everything about one POST, kept for review and research: the body exactly as received, the
    body sent to Fusion, every byte written back (status line, headers, JSON or SSE stream), and
    timings. Files: <capture_dir>/<UTC date>/<HHMMSS>-<id>.{request.json,fusion.json,response.http,meta.json}"""

    def __init__(self, root, handler, raw, bodies=True):
        self.bodies = bodies
        now = time.time()
        self.folder = os.path.join(root, time.strftime("%Y-%m-%d", time.gmtime(now)))
        self.id = "%s-%s" % (time.strftime("%H%M%S", time.gmtime(now)), uuid.uuid4().hex[:8])
        self.base = os.path.join(self.folder, self.id)
        self.started = time.monotonic()
        self.writes = 0
        self.bytes_out = 0
        self._chunks = []
        self._status = None
        self._sse_ping_event = False
        self.headers_seconds = self.first_body_seconds = self.first_data_seconds = None
        self.meta = {
            "id": self.id,
            "received": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now)) + ".%03dZ" % int(now % 1 * 1000),
            "client": handler.client_address[0],
            "method": handler.command,
            "path": handler.path,
            "headers": [[k, v] for k, v in handler.headers.items()
                        if k.lower() not in ("authorization", "x-api-key", "api-key",
                                             "proxy-authorization", "cookie")],
            "request_bytes": len(raw),
            "capture_bodies": bodies,
        }
        if bodies:
            _capture_writer.enqueue(self.folder, self.base + ".request.json", raw)

    def fusion_body(self, body):
        if self.bodies:
            self.fusion_body_bytes(json.dumps(body, ensure_ascii=False).encode())

    def fusion_body_bytes(self, payload_bytes):
        if self.bodies:
            _capture_writer.enqueue(self.folder, self.base + ".fusion.json", payload_bytes)

    def write(self, data):
        elapsed = round(time.monotonic() - self.started, 3)
        data = bytes(data)
        self.writes += 1
        if self.writes == 1:
            self.headers_seconds = elapsed            # send_response/end_headers come first
            try:
                self._status = int(data.split(b"\r\n", 1)[0].split()[1])
            except (ValueError, IndexError):
                pass
        else:
            if self.first_body_seconds is None:
                self.first_body_seconds = elapsed     # may be a ": keep-alive" comment
            if self.first_data_seconds is None and (
                data.startswith((b"data:", b"event:")) or b"\ndata:" in data
                or data in (b"\n", b"\r\n")
            ):
                for line in data.splitlines():
                    if line.startswith(b"event:"):
                        self._sse_ping_event = _is_sse_ping_event(line)
                    elif not line:
                        self._sse_ping_event = False
                    elif line.startswith(b"data:") and not self._sse_ping_event:
                        try:
                            ping = _is_sse_ping_object(json.loads(line[5:].strip()))
                        except (ValueError, RecursionError):
                            ping = False
                        if not ping:
                            self.first_data_seconds = elapsed
                            break
        self.bytes_out += len(data)
        if self.bytes_out <= CAPTURE_RESPONSE_MAX_BYTES:
            self._chunks.append(data)

    def flush(self):
        pass

    def close(self, info):
        self.meta.update(info)
        self.meta.update(status=self._status, response_bytes=self.bytes_out,
                         headers_seconds=self.headers_seconds,
                         first_body_seconds=self.first_body_seconds,
                         first_data_seconds=self.first_data_seconds,
                         total_seconds=round(time.monotonic() - self.started, 3))
        _capture_writer.enqueue(self.folder, self.base + ".response.http", self._chunks)
        _capture_writer.enqueue(self.folder, self.base + ".meta.json",
                                json.dumps(self.meta, ensure_ascii=False, indent=1).encode("utf-8"))
        self._chunks = []


class Tee:
    """Wraps the handler's wfile: the caller gets every byte first, the capture gets a copy."""

    def __init__(self, inner, capture):
        self.inner, self.capture = inner, capture

    def write(self, data):
        n = self.inner.write(data)
        if self.capture is not None:
            try:
                self.capture.write(data)
            except OSError as exc:              # a full disk must not break the answer
                log(event="capture_error", error=repr(exc)[:200])
                self.capture = None
        return n

    def flush(self):
        self.inner.flush()
        if self.capture is not None:
            try:
                self.capture.flush()
            except OSError:
                self.capture = None

    def __getattr__(self, name):
        return getattr(self.inner, name)


class ActiveUpstream:
    """Share the connected socket with the caller watcher for each attempt."""

    def __init__(self):
        self.done = threading.Event()
        self.gone = threading.Event()
        self.delivered = False
        self._lock = threading.Lock()
        self._socket = None

    def mark_delivered(self):
        """Record a flushed response even if the caller watcher already saw EOF."""
        with self._lock:
            self.delivered = True
            self.done.set()

    def attach(self, sock):
        with self._lock:
            if self.gone.is_set():
                return False
            self._socket = sock
            return True

    def detach(self):
        with self._lock:
            self._socket = None

    def cancel(self):
        with self._lock:
            if self.gone.is_set() or self.done.is_set():
                return
            self.gone.set()
            if self._socket is not None:
                try:
                    self._socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def _configure_caller_socket(sock):
    if sock is None:
        return
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except OSError:
        pass
    for option, value in (("TCP_NODELAY", 1),
                          ("TCP_KEEPIDLE", CALLER_KEEPALIVE_IDLE_SECONDS),
                          ("TCP_KEEPINTVL", CALLER_KEEPALIVE_INTERVAL_SECONDS),
                          ("TCP_KEEPCNT", CALLER_KEEPALIVE_COUNT)):
        try:
            sock.setsockopt(socket.IPPROTO_TCP, getattr(socket, option), value)
        except (AttributeError, OSError):
            pass
    if CALLER_READ_TIMEOUT_SECONDS > 0:
        try:
            sock.settimeout(CALLER_READ_TIMEOUT_SECONDS)
        except OSError:
            pass


def _clear_caller_read_timeout(sock):
    if sock is not None:
        try:
            sock.settimeout(None)
        except OSError:
            pass


RESCUE_TIMEOUT = 310
_RESCUE_LOCK = threading.Lock()
_RESCUE_ACTIVE = 0
RESCUE_BODY_LIMIT = 32 * 1024 * 1024
_RESCUE_STRATEGIES = {"universal-prepass-native", "universal-rlm", "universal-mapreduce",
                      "universal-rlm-fallback-mr", "universal-hybrid", "native", "batch-judge", "tool-images", "table-tsv",
                      "source-filter", "citation-selection", "observation-masking", "modality-moa", "rlm"}


def _rescue_eligible(raw, count, confirmed=False):
    # Only confirmed backend counts can bypass the margin on local estimates.
    margin = 0 if confirmed else OVER1M_SAFETY_MARGIN
    return bool(raw) and type(count) is int and count > MAX_CONTEXT_TOKENS + margin


def _rescue_json(data, *, arguments=False):
    def finite(value):
        # The stdlib decoder permits NaN, Infinity and overflowed exponents.
        number = float(value)
        if not -float("inf") < number < float("inf"):
            raise ValueError("Invalid rescue number")
        return number

    value = json.loads(data, parse_float=finite, parse_constant=finite)
    if not isinstance(value, dict) or ("error" in value and not arguments):
        raise ValueError("Invalid rescue object")
    return value


def _rescue_completion(data, anthropic):
    def text(value):
        return isinstance(value, str) and bool(value.strip())

    body = _rescue_json(data.decode("utf-8"))
    if anthropic:
        blocks = body.get("content")
        return (body.get("role", "assistant") == "assistant" and body.get("stop_reason") != "max_tokens"
                and isinstance(blocks, list) and bool(blocks)
                and all(isinstance(b, dict) and (
                    (b.get("type") == "text" and text(b.get("text"))) or
                    (b.get("type") == "tool_use" and text(b.get("id")) and text(b.get("name"))
                     and isinstance(b.get("input"), dict))) for b in blocks))
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    if (choices[0].get("finish_reason") == "length" or not isinstance(message, dict)
            or message.get("role", "assistant") != "assistant"):
        return False
    calls = message.get("tool_calls")
    if calls is None or calls == []:
        return text(message.get("content"))
    if not isinstance(calls, list):
        return False
    for call in calls:
        fn = call.get("function") if isinstance(call, dict) else None
        if (not isinstance(fn, dict) or call.get("type") != "function" or not text(call.get("id"))
                or not text(fn.get("name")) or not text(fn.get("arguments"))):
            return False
        _rescue_json(fn["arguments"], arguments=True)
    return True


def _rescue_first_frame(reply, remaining, anthropic):
    # read1 may split the first field name or its JSON at any byte. Inspect
    # only the opening event before streaming the rest under the same timer.
    chunks = bytearray()
    offset = 0
    saw_event = False
    while len(chunks) <= RESCUE_BODY_LIMIT:
        remaining()
        chunk = reply.read1(65536)
        if not chunk:
            break
        chunks.extend(chunk)
        if len(chunks) > RESCUE_BODY_LIMIT:
            break
        if b"\n" not in chunk:
            continue
        while True:
            end = chunks.find(b"\n", offset)
            if end < 0:
                break
            line = chunks[offset:end].strip()
            offset = end + 1
            if not line and not saw_event:
                continue
            if anthropic and not saw_event and line == b"event: message_start":
                saw_event = True
                continue
            if not line.startswith(b"data:"):
                raise ValueError("Invalid first rescue field")
            event = _rescue_json(line[5:].decode("utf-8"))
            choices = event.get("choices")
            if anthropic:
                if event.get("type") == "message_start":
                    return bytes(chunks)
            elif (isinstance(choices, list) and choices and isinstance(choices[0], dict)
                  and isinstance(choices[0].get("delta"), dict) and choices[0]["delta"]):
                return bytes(chunks)
            raise ValueError("Invalid first rescue payload")
    raise ValueError("Incomplete first rescue frame")


class Handler(BaseHTTPRequestHandler):
    server_version = "fusion-backup-router"
    config = None
    _headers_sent = False

    def setup(self):
        BaseHTTPRequestHandler.setup(self)
        _configure_caller_socket(self.connection)

    def handle_one_request(self):
        self._headers_sent = False
        return super().handle_one_request()

    def log_message(self, fmt, *args):
        pass

    # ONLY_400 (2026-11-24, 用户要求)：API 错误默认返回 400，GET /health 保留 503。
    # Unknown models preserve HTTP 404 and uncommitted empty Anthropic streams preserve HTTP 502.
    # 429 限流、504 排队超时、502 上游不可达、401/404/500 —— 统统以 400 发出。
    # 原因：调用方的客户端只按 400 处理，其他码会被当成硬失败。
    # 代价：调用方无法再从状态码区分"请求本身要改"和"我们忙，稍后重试"，
    #       只能读错误正文里的 type/message（这两个字段原样保留，没有被改）。
    # 真实状态码仍然写进 backup-router.log 的 status 字段，排查不受影响。
    # 回滚：删掉本方法即可，备份在同目录 .pre-only400.<时间戳>
    def send_response(self, code, *args, preserve_status=False, **kwargs):
        self._headers_sent = True
        if (not preserve_status and isinstance(code, int) and code >= 400
                and not (code == 503 and getattr(self, "command", None) == "GET"
                         and strip_version(self.path.split("?", 1)[0]) == "/health")):
            code = 400
        return BaseHTTPRequestHandler.send_response(self, code, *args, **kwargs)

    # -- helpers
    def send_json(self, status, obj, headers=None, *, preserve_status=False):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status, preserve_status=preserve_status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    # Anthropic has a fixed set of error type names; map ours onto it.
    ANTHROPIC_ERROR_TYPES = {"not_found": "not_found_error", "model_not_found": "not_found_error",
                             "invalid_request_error": "invalid_request_error",
                             "fusion_unreachable": "api_error", "internal_error": "api_error",
                             "authentication_error": "authentication_error"}

    # INV_400 (2026-11-24, 用户要求)：错误 type 一律 invalid_request_error。
    # message 保留原文 —— 它是唯一能区分「对话超 1M 要裁剪」和「我们忙，稍后重试」的信息。
    # 要连 message 也固定成 "invalid request"，把下面 message 改成常量即可。
    INVALID_KIND = "invalid_request_error"

    def error(self, status, kind, message, anthropic=False, *, preserve_status=False):
        body = {"type": "error"} if anthropic else {}
        body["error"] = {"type": kind if preserve_status else self.INVALID_KIND, "message": message}
        self.send_json(status, body, preserve_status=preserve_status)

    def authorized(self):
        """No key configured, or the caller sent one: "Authorization: Bearer <key>" (OpenAI style)
        or "x-api-key: <key>" (Anthropic style)."""
        if not self.config.api_keys:
            return True
        sent = [self.headers.get(name, "").strip() for name in ("x-api-key", "api-key")]
        auth = self.headers.get("Authorization", "").strip()
        sent.append(auth[7:].strip() if auth[:7].lower() == "bearer " else auth)
        return any(s and hmac.compare_digest(s.encode(), k.encode())
                   for s in sent for k in self.config.api_keys)

    def wants_anthropic(self):
        return bool(self.headers.get("anthropic-version") or self.headers.get("x-api-key")) or \
            strip_version(self.path.split("?", 1)[0]).startswith("/messages")

    def read_body(self):
        length_header = self.headers.get("Content-Length")
        length = 0
        if length_header is not None:
            digits = length_header.strip(" \t")
            if re.fullmatch(r"[0-9]+", digits) is None:
                raise ValueError("invalid Content-Length")
            length = int(digits)
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            # http.server does not de-chunk; every vendor endpoint accepts a chunked body, and
            # clients that stream their request body (httpx/aiohttp generators, nginx hops) send one.
            chunks = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                head = line.split(b";", 1)[0].strip()
                if not line.endswith(b"\n") or re.fullmatch(rb"[0-9a-fA-F]+", head) is None:
                    raise ValueError("invalid chunk size")
                size = int(head, 16)
                total += size
                if total > MAX_REQUEST_BYTES:
                    raise ValueError("request body exceeds maximum size")
                if size == 0:
                    break
                chunk = self.rfile.read(size)
                if len(chunk) != size:
                    raise ValueError("incomplete request body")
                if self.rfile.read(2) != b"\r\n":
                    raise ValueError("invalid chunk ending")
                chunks.append(chunk)
            for _ in range(65):  # Up to 64 trailer fields followed by the blank line.
                line = self.rfile.readline(65536)
                if line in (b"\r\n", b"\n"):
                    return b"".join(chunks)
                if not line.endswith(b"\n"):
                    raise ValueError("incomplete request body")
            raise ValueError("too many chunk trailers")
        if length > MAX_REQUEST_BYTES:
            raise ValueError("request body exceeds maximum size")
        body = self.rfile.read(length) if length else b""
        if len(body) != length:
            raise ValueError("incomplete request body")
        return body

    def probe(self, base, *, anthropic=False):
        """Check gateway reachability or bridge liveliness."""
        root = base.rsplit("/v1", 1)[0]
        state = "down"
        timeout = 3
        paths = ("/health/liveliness",) if anthropic else ("/health", "/v1/models")
        for path in paths:
            conn = None
            try:
                conn, target = connect(root, path, timeout, connect_timeout=timeout)
                conn.request("GET", target)
                status = conn.getresponse().status
                if status == 200:
                    return "ok"
                if not anthropic:
                    state = "up"
            except (OSError, http.client.HTTPException):
                if conn is None:
                    break  # A different path cannot fix a failed connection.
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
        return state

    def _probe_peers(self, bases, batch, *, anthropic=False):
        if not bases:
            return "down"
        if len(bases) == 1:
            return self.probe(bases[0], anthropic=anthropic)
        state = "down"
        futures = []
        try:
            for base in bases:
                future = _health_probe_pool.submit(self.probe, base, anthropic=anthropic)
                futures.append(future)
                batch.append(future)
            for future in as_completed(futures):
                result = future.result()
                if result == "ok":
                    return result
                if result == "up":
                    state = result
        finally:
            for future in futures:
                future.cancel()
        return state

    def _health_probe_states(self, openai_bases, anthropic_bases):
        global _health_probe_cache
        bases = tuple(dict.fromkeys(openai_bases)), tuple(dict.fromkeys(anthropic_bases))
        with _health_probe_lock:
            _health_probe_futures[:] = [future for future in _health_probe_futures
                                        if not future.done()]
            if _health_probe_cache is not None:
                config, cached_bases, states, expires = _health_probe_cache
                if config is self.config and cached_bases == bases:
                    # A reachable peer can finish the response early. Keep sharing that result
                    # until running probes finish even if a blackholed peer outlives the TTL.
                    if time.monotonic() < expires or _health_probe_futures:
                        return states
            # A drain changes the live bases. Wait for old probes before starting the new batch.
            if _health_probe_futures:
                wait(_health_probe_futures)
                _health_probe_futures.clear()
            _health_probe_cache = None
            states = (self._probe_peers(bases[0], _health_probe_futures),
                      self._probe_peers(bases[1], _health_probe_futures, anthropic=True))
            _health_probe_cache = (self.config, bases, states,
                                   time.monotonic() + HEALTH_PROBE_TTL_SECONDS)
            return states

    def model_rows(self):
        """List the canonical names and aliases registered in the model table."""
        now = int(time.time())
        rows = []
        for accepted, (name, _) in sorted(self.config.models.items()):
            rows.append({"id": accepted, "object": "model", "created": now,
                         "owned_by": "fusion-backup", "root": name})
        return rows

    # -- routes
    def do_GET(self):
        _clear_caller_read_timeout(getattr(self, "connection", None))
        try:
            path = strip_version(self.path.split("?", 1)[0])
            if path == "/models":
                if not self.authorized():
                    return self.error(401, "authentication_error", "invalid api key", self.wants_anthropic())
                rows = self.model_rows()
                if self.headers.get("anthropic-version"):
                    return self.send_json(200, {"data": [
                        {"type": "model", "id": r["id"], "display_name": r["id"],
                         "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} for r in rows],
                        "has_more": False})
                self.send_json(200, {"object": "list", "data": rows})
            elif path == "/health":
                peers = self.config.fusion_peers
                live = [peer for peer in peers if not peer.draining()]
                if peers:
                    openai_bases = [peer.openai for peer in live]
                    anthropic_bases = [peer.anthropic for peer in live]
                else:
                    openai_bases = [self.config.fusion_openai]
                    anthropic_bases = [self.config.fusion_anthropic]
                openai_state, anthropic_state = self._health_probe_states(openai_bases, anthropic_bases)
                models = {}
                for name, model in self.config.models.values():
                    models[name] = {"family": model.get("family"), "primary": bool(model.get("primary"))}
                down = [n for n, s in (("openai", openai_state), ("anthropic", anthropic_state))
                        if s == "down"]
                self.send_json(503 if down else 200, {
                    "status": "ok" if not down else "unreachable: " + ",".join(down),
                    "openai": openai_state, "anthropic": anthropic_state,
                    "thinking_policy": read_thinking_policy(self.config.thinking_policy_file),
                    "fusion_model": self.config.fusion_model, "models": models,
                    "kv_poller_peers": sum(p.kv_usage() is not None for p in peers)})
            else:
                self.error(404, "not_found", "unknown path", self.wants_anthropic())
        except Exception as exc:
            self._handle_route_error(exc)

    def do_POST(self):
        self.capture, self.capture_info, plain = None, {}, self.wfile
        try:
            path = strip_version(self.path.split("?", 1)[0])
            if path == "/chat/completions":
                self.route("openai", "/chat/completions")
            elif path in ("/messages", "/messages/count_tokens"):
                self.route("anthropic", path)
            else:
                self.error(404, "not_found", "unknown path", self.wants_anthropic())
        except Exception as exc:
            self._handle_route_error(exc)
        finally:
            self.wfile = plain
            if self.capture is not None:
                try:
                    self.capture.close(self.capture_info)
                except OSError as exc:
                    log(event="capture_error", error=repr(exc)[:200])
                if getattr(self, "connection", None) is None:
                    # Direct callers own the capture directory and can remove it on return.
                    flush_captures()

    def _handle_route_error(self, exc):
        self.close_connection = True
        if getattr(self, "capture_info", {}).get("traffic_class") == "over1m-bg":
            log(event="error", traffic_class="over1m-bg", error="background_error", headers_sent=self._headers_sent)
        else:
            log(event="error", path=self.path, error=repr(exc)[:300], headers_sent=self._headers_sent)
        if self._headers_sent:
            return
        try:
            self.error(500, "internal_error", "router error: %s" % type(exc).__name__,
                       self.wants_anthropic())
        except Exception:
            pass

    def route(self, protocol, sub_path):
        started = time.monotonic()
        anthropic = protocol == "anthropic"
        try:
            raw = self.read_body()
        except (socket.timeout, TimeoutError):
            self.close_connection = True
            log(event="caller_read_timeout", path=sub_path, seconds=round(time.monotonic() - started, 1))
            return
        except (ConnectionResetError, BrokenPipeError):
            self.close_connection = True
            log(event="caller_reset", path=sub_path, seconds=round(time.monotonic() - started, 1))
            return
        except ValueError as exc:
            self.close_connection = True
            return self.error(400, "invalid_request_error", str(exc), anthropic)
        _clear_caller_read_timeout(getattr(self, "connection", None))
        is_over1m_bg = (not anthropic and sub_path == "/chat/completions"
                        and self.headers.get("X-Fusion-Traffic-Class", "").strip().lower() == "over1m-bg")
        level = capture_level(self.config.capture_dir) if self.config.capture_dir else 0
        if is_over1m_bg:
            self.capture_info["traffic_class"] = "over1m-bg"
        elif level:
            try:
                self.capture = Capture(self.config.capture_dir, self, raw,
                                       bodies=(level == 2))
                self.wfile = Tee(self.wfile, self.capture)
            except OSError as exc:
                log(event="capture_error", error=repr(exc)[:200])
        if not self.authorized():
            self.capture_info = {"route": "rejected"}
            log(path=sub_path, status=401, reason="bad_api_key")
            return self.error(401, "authentication_error", "invalid api key", anthropic)
        preflight_enabled = (
            not is_over1m_bg and FAST_REJECT_OVER_1M and self.config.fusion_model in OVER1M_MODELS
            and sub_path in OVER1M_PATHS
        )
        cache = self.config.over1m_cache
        cache_key = None
        if preflight_enabled and cache.has_size(len(raw)):
            cache_key = cache.key(raw, sub_path, self.headers)
            if not self.config.has_primary:
                cached = cache.get(cache_key)
                if cached is not None:
                    return self.reject_over1m(sub_path, anthropic, started, cached, from_cache=True, raw=raw)
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return self.error(400, "invalid_request_error", "request body is not JSON", anthropic)
        if not isinstance(body, dict):
            return self.error(400, "invalid_request_error", "request body must be a JSON object", anthropic)
        requested = body.get("model")
        found = self.config.lookup(requested)
        if not found:
            return self.error(404, "model_not_found",
                              "model %r is not configured on this router" % requested, anthropic,
                              preserve_status=True)
        name, model = found
        family = model.get("family", "")
        stream = bool(body.get("stream"))
        effort = split_effort_suffix(requested)[1]
        reason = "no_primary"

        primary = {} if is_over1m_bg else (model.get("primary") or {})
        base_url = primary.get("anthropic_base_url" if anthropic else "base_url")
        if base_url:
            reason = self.try_primary(primary, base_url, sub_path, raw, anthropic)
            if reason is None:
                log(model=requested, path=sub_path, route="primary", status=self.primary_status,
                    seconds=round(time.monotonic() - started, 1))
                return
        elif primary.get("base_url") or primary.get("anthropic_base_url"):
            reason = "primary_protocol_unconfigured"
        if cache_key is not None and self.config.has_primary:
            cached = cache.get(cache_key)
            if cached is not None:
                return self.reject_over1m(sub_path, anthropic, started, cached, from_cache=True, raw=raw)
        explicit_moa = caller_explicit_moa(body)
        adjusted = {}
        remote_image_failures = 0
        thinking_policy = "passthrough"
        if sub_path in ("/chat/completions", "/messages"):
            thinking_policy = read_thinking_policy(self.config.thinking_policy_file)
        asked_thinking = (thinking_policy in ("default-off", "default-off-cap-low")
                          and caller_asked_thinking(body, effort))
        giant = is_giant_request(body, len(raw))
        if anthropic:
            fusion_body = to_fusion_anthropic(body, family, self.config, effort=effort)
            if sub_path == "/messages/count_tokens" and self.config.fusion_model in OVER1M_MODELS:
                count_body = dict(fusion_body)
                policy = read_thinking_policy(self.config.thinking_policy_file)
                if policy != "passthrough":
                    apply_thinking_policy(count_body, policy, asked_thinking=caller_asked_thinking(body, effort))
                count = anthropic_input_tokens(count_body)
                if count is not None:
                    self.capture_info = {"model": requested, "route": "local_count_tokens",
                                         "internal_status": 200, "stream": False}
                    self.send_json(200, {"input_tokens": count})
                    log(path=sub_path, route="local_count_tokens", status=200,
                        seconds=round(time.monotonic() - started, 4))
                    return
                adjusted["count_tokens_bridge_fallback"] = True
        else:
            # The local sidecar keeps separate system/developer messages. The Qwen4
            # template supports this. Retain legacy behavior for ordinary clients.
            preserve = (self.headers.get("X-Fusion-Over1M-No-Rescue") == "1"
                        and getattr(self, "client_address", (None,))[0] == "127.0.0.1")
            fusion_body = to_fusion_openai(body, family, self.config, effort, preserve_instructions=preserve)
        translated_kwargs = fusion_body.get("chat_template_kwargs")
        limit = fusion_body.get("max_tokens")
        if (isinstance(limit, int) and 0 < limit < SMALL_BUDGET_TOKENS
                and isinstance(translated_kwargs, dict) and translated_kwargs.get("enable_thinking") is False):
            adjusted["thinking_off_small_budget"] = limit
        if thinking_policy != "passthrough":
            apply_thinking_policy(fusion_body, thinking_policy, asked_thinking=asked_thinking)
            adjusted["thinking_policy"] = thinking_policy
        if is_over1m_bg:
            return self._route_over1m_bg(disable_moa(fusion_body), requested, family, stream, started)
        if preflight_enabled and len(raw) >= OVER1M_MIN_TEXT_CHARS:
            result = over1m_preflight(fusion_body, anthropic)
            if result is not None:
                message, count = result
                rejected = requested, stream, message, count, over1m_output_budget(fusion_body)
                cache.put(cache_key or cache.key(raw, sub_path, self.headers), rejected)
                return self.reject_over1m(sub_path, anthropic, started, rejected, raw=raw)
        if not anthropic:
            if isinstance(body.get("messages"), list):
                remote_image_failures = inline_images(fusion_body["messages"])
                if remote_image_failures > 0:
                    adjusted["remote_images_failed"] = remote_image_failures
            moved = sum(1 for index, message in enumerate(body.get("messages") or [])
                        if index and isinstance(message, dict) and message.get("role") == "system")
            if moved and not preserve:
                adjusted["system_as_user"] = moved
            images = sum(1 for m in body.get("messages") or [] if isinstance(m, dict)
                         and isinstance(m.get("content"), list)
                         for part in m["content"] if isinstance(part, dict)
                         and isinstance(part.get("image_url"), dict)
                         and str(part["image_url"].get("url", "")).startswith("http"))
            if images:
                adjusted["remote_images"] = images
        if self.capture is not None:
            self.capture_info = {"model": requested, "route": "fusion", "stream": stream,
                                 "adjusted": adjusted or None}
        # Derive affinity from the caller's original body.
        self.affinity_key = affinity_key(raw, body)
        self.rollout_key = rollout_affinity_key(body)
        self.template_key = template_affinity_key(body)
        self.over1m_upstream_error = None
        self.defer_overflow = preflight_enabled and "X-Fusion-Over1M-No-Rescue" not in self.headers
        self.maintenance_waited = 0.0
        status, note = self.relay_fusion(sub_path, fusion_body, requested, family, stream,
                                         anthropic, body.get("request_id"), request_bytes=len(raw),
                                         caller_explicit_moa=explicit_moa, is_giant=giant)
        if status == 400 and note is None and remote_image_failures > 0:
            note = "remote_image_fetch_failed"
        if preflight_enabled and status == 400 and self.over1m_upstream_error is not None:
            # The backend connection and peer reservation have been released.
            # Only an explicitly deferred response is still safe to replace.
            count = confirmed_overflow_count(self.over1m_upstream_error)
            if note == "confirmed_overflow":
                if self._rescue_overflow(sub_path, raw, requested, stream, count, confirmed=True):
                    return
            cache.put(cache_key or cache.key(raw, sub_path, self.headers),
                      (requested, stream, self.over1m_upstream_error, count, None))
            if note == "confirmed_overflow":
                self.capture_info.update(internal_status=400, note=note)
                return self.error(400, "invalid_request_error", self.over1m_upstream_error, anthropic)
        if self.maintenance_waited and status != 499:
            # Say so in backup-router.log, or a request that merely waited out a restart looks
            # like an unexplained slow one.
            note = "maintenance_wait_%.0fs%s" % (self.maintenance_waited,
                                                 "" if note is None else ";" + str(note))
        self.capture_info["note"] = note
        self.capture_info["internal_status"] = status
        scope = self.capture_info.get("affinity_scope")
        stream_handoffs = self.capture_info.get("stream_handoffs")
        log(model=requested, path=sub_path, route="fusion", reason=reason, status=status,
            stream=stream, note=note, adjusted=adjusted or None,
            # Which stack served it, and which were skipped on the way, belong in the log
            # and not only in the capture: with two executors this is the first thing to
            # look at when one of them misbehaves.
            peer=self.capture_info.get("fusion_peer"),
            peers_away=self.capture_info.get("peers_away"),
            peer_loads=self.capture_info.get("peer_loads"),
            peer_raw_loads=self.capture_info.get("peer_raw_loads"),
            request_weight=self.capture_info.get("request_weight"),
            congestion_moa_skip=self.capture_info.get("congestion_moa_skip"),
            seconds=round(time.monotonic() - started, 1),
            **({"affinity_scope": scope} if scope else {}),
            **({"stream_handoffs": stream_handoffs} if stream_handoffs else {}),
            **({"giant": True} if self.capture_info.get("giant") else {}))

    def _route_over1m_bg(self, body, requested, family, stream, started):
        """One background reservation only. No affinity, fallback or external traffic."""
        path = "/chat/completions"
        local = getattr(self, "client_address", (None,))[0] in ("127.0.0.1", "::1")
        pool_tier = self.config.over1m_pool_tier() if local else "red"
        req_tier = self.headers.get("X-Fusion-Over1M-Tier", "").strip().lower()
        tier = "yellow" if pool_tier == "green" and req_tier == "yellow" else pool_tier
        self.capture_info.update(route="fusion", pool_tier=pool_tier, effective_tier=tier)
        # Counts only, no keys or access-order changes. These allow a quiescent
        # canary to check both foreground tables across background dispatch.
        affinity_before = (len(self.config._affinity), len(self.config._turn1_seeds))
        peer = self.config.reserve_over1m_bg(tier)
        status, note = 429, "over1m_bg_shed"
        try:
            if peer is None:
                return self.error(429, note, note, preserve_status=True)
            self.capture_info["fusion_peer"] = peer.name
            status, note = 502, "background_error"
            if peer is self.config.over1m_scavenger:
                base = peer.openai_base
                body["model"] = peer.model
                body.pop("metadata", None)
                body.pop("moa", None)
            else:
                base = peer.openai
            if isinstance(body.get("messages"), list):
                inline_images(body["messages"])
            self.defer_overflow = False
            self.maintenance_waited = 0.0
            upstream = ActiveUpstream()
            try:
                threading.Thread(target=self.watch_caller, args=(upstream,), daemon=True).start()
                status, note = self._relay_fusion(base, path, body, requested, family, stream,
                                                  False, body.get("request_id"), upstream)
            finally:
                upstream.done.set()
        finally:
            if peer is not None:
                peer.leave()
            self.capture_info.update(internal_status=status, note=note)
            log(route="fusion", path=path, traffic_class="over1m-bg", pool_tier=pool_tier,
                affinity_before=affinity_before,
                affinity_after=(len(self.config._affinity), len(self.config._turn1_seeds)),
                effective_tier=tier, fusion_peer=self.capture_info.get("fusion_peer"),
                status=status, note=note, seconds=round(time.monotonic() - started, 3))

    def _rescue_overflow(self, path, raw, model, stream, count, *, confirmed=False):
        # Only called from the authenticated overlength rejection branch.
        if not _rescue_eligible(raw, count, confirmed):
            return False
        started = time.monotonic()
        deadline = started + RESCUE_TIMEOUT
        anthropic = path == "/messages"
        global _RESCUE_ACTIVE
        pool_tier = None
        strategy, outcome = "none", "disabled"
        peer = timer = None
        caller = getattr(self, "connection", None)
        active = ActiveUpstream()
        committed = False
        sidecar_status = error_name = None
        admitted = False

        def remaining():
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError()
            if active.gone.is_set():
                raise ConnectionAbortedError()
            return seconds

        def bound_write():
            seconds = remaining()
            if caller is not None:
                caller.settimeout(seconds)

        try:
            if "X-Fusion-Over1M-No-Rescue" in self.headers:
                outcome = "recursion_blocked"
                return False
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            try:
                with open(os.path.join(root, "OVER1M-RESCUE"), "rb") as switch:
                    mode = switch.read(32).strip()
            except OSError:
                return False
            if mode not in (b"auto", b"rlm", b"mapreduce"):
                return False
            strategy = mode.decode("ascii")
            pool_tier = self.config.over1m_pool_tier() if self.config is not None else "green"
            if pool_tier == "red":
                outcome = "pool_busy_shed"
                return False
            with _RESCUE_LOCK:
                if _RESCUE_ACTIVE < (2 if pool_tier == "yellow" else 4):
                    _RESCUE_ACTIVE += 1
                    admitted = True
            if not admitted:
                outcome = "busy"
                return False
            outcome = "connect_error"
            peer = http.client.HTTPConnection("127.0.0.1", 18049, timeout=remaining())
            peer.connect()
            # HTTPResponse can own the socket after getresponse clears peer.sock.
            # Interrupt even trickled header lines and fixed-size body reads.
            active.attach(peer.sock)
            timer = threading.Timer(remaining(), active.cancel)
            timer.daemon = True
            timer.start()
            if caller is not None:
                threading.Thread(target=self.watch_caller, args=(active,), daemon=True).start()
            remaining()
            peer.request("POST", "/v1" + path, raw, {
                "Content-Type": "application/json",
                "X-Fusion-Over1M-Mode": strategy,
                "X-Fusion-Over1M-Tier": pool_tier,
                "X-Fusion-Over1M-Orig-Tokens-Est": str(count)})
            with peer.getresponse() as reply:
                remaining()
                sidecar_status = reply.status
                if sidecar_status != 200:
                    outcome = "busy" if sidecar_status == 429 else "rejected"
                    return False
                outcome = "invalid_response"
                kind = reply.getheader("Content-Type", "").split(";")[0].strip().lower()
                if kind != ("text/event-stream" if stream else "application/json"):
                    return False
                headers = reply.getheaders()
                for key, value in headers:
                    if key.lower() == "x-fusion-over1m-strategy" and value in _RESCUE_STRATEGIES:
                        strategy = value
                if stream:
                    first = _rescue_first_frame(reply, remaining, anthropic)
                else:
                    lengths = [int(v) for k, v in headers if k.lower() == "content-length"]
                    if len(lengths) > 1 or (lengths and not 0 < lengths[0] <= RESCUE_BODY_LIMIT):
                        return False
                    first = reply.read(RESCUE_BODY_LIMIT + 1)
                    remaining()
                    if (len(first) > RESCUE_BODY_LIMIT or (lengths and len(first) != lengths[0])
                            or not _rescue_completion(first, anthropic)):
                        return False

                outcome = "client_disconnect"  # A downstream write failure.
                bound_write()
                self.capture_info = dict(model=model, route="over1m_sidecar", stream=stream)
                committed = True
                self.send_response(200)
                self.send_header("Content-Type", kind)
                if not stream:
                    self.send_header("Content-Length", str(len(first)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.close_connection = True
                for name, value in headers:
                    if name.lower().startswith("x-fusion-over1m-") and "\r" not in value and "\n" not in value:
                        self.send_header(name, value)
                self.end_headers()
                tail = b""
                while first:
                    outcome = "client_disconnect"
                    bound_write()
                    self.wfile.write(first)
                    self.wfile.flush()
                    if not stream:
                        break
                    outcome = "invalid_response"
                    tail = (tail + first[-1024:])[-1024:]
                    remaining()
                    first = reply.read1(65536)
                remaining()
                active.mark_delivered()
                if stream and not (b"event: message_stop\n" in tail if anthropic
                                   else tail.rstrip().endswith(b"data: [DONE]")):
                    return True  # Already committed. Log the missing terminator, never retry.
                outcome = "ok"
                return True
        except (TimeoutError, socket.timeout):
            outcome, error_name = "timeout", "ETIMEDOUT"
        except OSError as exc:
            error_name = errno.errorcode.get(exc.errno, "UNKNOWN")
        except (http.client.HTTPException, ValueError, RecursionError, RuntimeError):
            pass  # outcome tracks the failing stage. Never log payloads or exception text.
        finally:
            active.done.set()
            if timer is not None:
                timer.cancel()
            try:
                if peer is not None:
                    peer.close()
            except OSError as exc:
                error_name = error_name or errno.errorcode.get(exc.errno, "UNKNOWN")
            finally:
                if admitted:
                    with _RESCUE_LOCK:
                        _RESCUE_ACTIVE -= 1
            if not active.delivered:
                if time.monotonic() >= deadline:
                    outcome = "timeout"
                elif active.gone.is_set():
                    outcome = "client_disconnect"
            log(route="over1m_sidecar", pool_tier=pool_tier, protocol="anthropic" if anthropic else "openai",
                stream=bool(stream), strategy=strategy, outcome=outcome, committed=committed,
                status=499 if outcome == "client_disconnect" else (200 if committed else 400),
                sidecar_status=sidecar_status, errno=error_name,
                total_seconds=round(time.monotonic() - started, 4))
        if committed or outcome == "client_disconnect":
            self.close_connection = True
            return True
        return False

    def reject_over1m(self, path, anthropic, started, result, from_cache=False, raw=None):
        model, stream, message, count, output_budget = result
        confirmed = from_cache and output_budget is None and count is not None
        if self._rescue_overflow(path, raw, model, stream, count, confirmed=confirmed):
            return
        note = "fast_over_1m_cache" if from_cache else "fast_over_1m:text_tokens_lower_bound=%d" % count
        self.capture_info = {"model": model, "route": "fusion_preflight", "stream": stream,
                             "note": note, "internal_status": 400, "fast_over_1m_tokens": count,
                             "fast_over_1m_output_budget": output_budget}
        if not _rescue_eligible(raw, count, confirmed):
            log(model=model, path=path, route="fusion_preflight", status=400, stream=stream,
                note=note, fast_over_1m_tokens=count, seconds=round(time.monotonic() - started, 4))
        return self.error(400, "invalid_request_error", message, anthropic)

    def record_over1m_error(self, status, message):
        if (status == 400 and isinstance(message, str) and len(message) <= 4096
                and _OVER1M_CONTEXT_ERROR.search(message)):
            self.over1m_upstream_error = message
            return (getattr(self, "defer_overflow", False) and not self._headers_sent
                    and confirmed_overflow_count(message) is not None)
        return False

    # -- primary: forwarded unchanged; falls back only before anything was sent to the caller
    primary_status = None

    def try_primary(self, primary, base_url, sub_path, raw, anthropic):
        key_env = primary.get("api_key_env")
        if key_env and not os.environ.get(key_env):
            # Configured to use its own key but the key is not in the environment: go to Fusion
            # rather than forwarding the caller's own credential to the vendor.
            return "primary_key_missing"
        headers = {"Content-Type": "application/json"}
        if key_env:
            headers["Authorization"] = "Bearer " + os.environ[key_env]
            if anthropic:
                headers["x-api-key"] = os.environ[key_env]
        else:
            for key in ("Authorization", "x-api-key"):
                if self.headers.get(key):
                    headers[key] = self.headers[key]
        for key in ("anthropic-version", "anthropic-beta"):
            if self.headers.get(key):
                headers[key] = self.headers[key]
        conn = resp = None
        try:
            try:
                conn, target = connect(base_url.rstrip("/"), sub_path,
                                       float(primary.get("timeout_seconds", self.config.primary_timeout)))
                conn.request("POST", target, body=raw, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                return "primary_%s" % type(exc).__name__
            if resp.status in FALLBACK_STATUS:
                return "primary_http_%d" % resp.status
            self.primary_status = resp.status
            self.send_response(resp.status)
            for key, value in resp.getheaders():
                if key.lower() in ("content-type", "retry-after", "x-request-id"):
                    self.send_header(key, value)
            self.send_header("X-Fusion-Backup", "primary")
            self.end_headers()
            while True:
                chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            return None
        finally:
            try:
                if resp is not None:
                    resp.close()
            except OSError:
                pass
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass

    # -- Fusion-MoA
    def _poll_caller(self, upstream, timeout=0):
        """True for readable caller sockets, including EOF. Never consume caller bytes."""
        sock = self.connection
        try:
            if hasattr(select, "poll"):
                # Use poll(2) instead of select(2): select() fails with ValueError once
                # fd >= FD_SETSIZE (1024) on Linux, which previously aborted healthy
                # high-concurrency callers as 499 caller_gone before picking a peer.
                fd = sock.fileno()
                if fd < 0:
                    upstream.cancel()
                    return True
                poller = select.poll()
                poller.register(fd, select.POLLIN)
                timeout_ms = 0 if timeout <= 0 else max(1, int(timeout * 1000))
                events = poller.poll(timeout_ms)
                if not events:
                    return False
                mask = events[0][1]
                if mask & (select.POLLERR | select.POLLNVAL):
                    upstream.cancel()
                    return True
                if (mask & select.POLLIN) and sock.recv(1, socket.MSG_PEEK):
                    return True  # More caller bytes, e.g. a pipelined request.
            else:
                readable, _, _ = select.select([sock], [], [], timeout)
                if not readable:
                    return False
                if sock.recv(1, socket.MSG_PEEK):
                    return True  # More caller bytes, e.g. a pipelined request.
        except (OSError, ValueError):
            pass
        upstream.cancel()
        return True

    def watch_caller(self, upstream):
        while not upstream.done.is_set() and not upstream.gone.is_set():
            if self._poll_caller(upstream, timeout=1.0):
                return

    def _caller_gone(self, upstream):
        if not upstream.gone.is_set():
            # EOF and upstream failure can become readable on the same scheduler turn.
            self._poll_caller(upstream)
        return upstream.gone.is_set()

    def relay_fusion(self, sub_path, body, requested, family, stream, anthropic, request_id=None,
                     *, request_bytes=0, caller_explicit_moa=False, is_giant=False):
        strip_synthetic_usage = False
        if not anthropic and stream and isinstance(body, dict) and sub_path == "/chat/completions":
            orig_so = body.get("stream_options")
            caller_wants_usage = isinstance(orig_so, dict) and orig_so.get("include_usage") is True
            if not caller_wants_usage:
                strip_synthetic_usage = True
                stream_options = dict(orig_so) if isinstance(orig_so, dict) else {}
                stream_options["include_usage"] = True
                body = dict(body, stream_options=stream_options)
        base_key = getattr(self, "affinity_key", None)
        rollout_key = getattr(self, "rollout_key", None)
        template_key = getattr(self, "template_key", None)
        key = rollout_key or base_key
        # Reserving capacity is provisional. Publish affinity only after a clean delivery.
        sticky = self.config.recall_peer(key)
        scope = None
        if rollout_key is not None and sub_path != "/messages/count_tokens":
            if sticky is not None:
                scope = "rollout"
            else:
                sticky = self.config.claim_turn1_seed(base_key)
                if sticky is not None:
                    scope = "turn1_seed"
        extra_weight = request_extra_weight(request_bytes)
        raw_loads = {}
        upstream = ActiveUpstream()
        reserved = None
        if is_giant:
            self.capture_info["giant"] = True
        threading.Thread(target=self.watch_caller, args=(upstream,), daemon=True).start()
        try:
            peers, peer_loads = self.config.peer_order(
                key, reserve_weight=extra_weight, raw_loads=raw_loads, is_giant=is_giant,
                template_key=template_key, sticky_override=sticky, request_bytes=request_bytes,
                anthropic=anthropic, defer_affinity=True)
            if peers:
                reserved = peers[0]
                self.capture_info["peer_raw_loads"] = raw_loads
                self.capture_info["peer_loads"] = dict(zip((p.name for p in peers), peer_loads))
                kv_usage = {p.name: round(v, 4) for p in peers for v in (p.kv_usage(),) if v is not None}
                if kv_usage:
                    self.capture_info["peer_kv_usage"] = kv_usage
                self.capture_info["affinity"] = ("new" if sticky is None else
                                                 "kept" if sticky == peers[0].name else "moved")
                if sticky is not None and sticky != peers[0].name:
                    self.capture_info["affinity_left"] = sticky
                if scope is None and template_key is not None and sticky is None:
                    cohort = self.config._template_cohort(peers, template_key, sticky, is_giant)
                    if cohort and any(load is not None and name not in cohort
                                      for name, load in raw_loads.items()):
                        scope = "template"
                if scope is not None:
                    self.capture_info["affinity_scope"] = scope
            if extra_weight:
                self.capture_info["request_weight"] = 1.0 + extra_weight
            skipped = []
            stream_handoffs = 0
            # Aliases sharing a bridge are independent gateways. Legacy peers
            # sharing its default model still represent one retry target.
            targets = [(peer, (peer.anthropic, peer.anthropic_model or self.config.fusion_model)
                        if anthropic else (peer.openai, None)) for peer in peers]
            remaining_targets = {target for _, target in targets}
            tried_targets = set()
            while targets:
                peer, target_key = targets.pop(0)
                base, target_model = target_key
                if self._caller_gone(upstream):
                    return 499, "caller_gone"
                if target_key in tried_targets:
                    if reserved is peer:
                        peer.leave(extra_weight, is_giant=is_giant)
                        reserved = None
                    skipped.append(peer.name)
                    continue
                remaining_targets.remove(target_key)
                upstream.bridge_failed = False
                if reserved is None:
                    peer.enter(extra_weight, is_giant=is_giant)
                    reserved = peer
                try:
                    attempt_body = body
                    if not caller_explicit_moa:
                        skip_reason = peer.congestion_reason(request_bytes=request_bytes)
                        if skip_reason:
                            attempt_body = disable_moa(body)
                            self.capture_info["congestion_moa_skip"] = skip_reason
                        else:
                            self.capture_info.pop("congestion_moa_skip", None)
                    if anthropic and peer.anthropic_model:
                        attempt_body = dict(attempt_body, model=target_model)
                    payload = json.dumps(attempt_body, ensure_ascii=False).encode()
                    if self.capture is not None:
                        self.capture.fusion_body_bytes(payload)
                    status, note = self._relay_fusion(
                        base, sub_path, attempt_body, requested, family, stream, anthropic, request_id,
                        upstream, allow_handoff=bool(remaining_targets), payload=payload,
                        strip_synthetic_usage=strip_synthetic_usage,
                        allow_stream_handoff=(bool(remaining_targets)
                                              and stream_handoffs < STREAM_HANDOFF_MAX_RETRIES),
                    )
                except (OSError, http.client.HTTPException):
                    if self._caller_gone(upstream):
                        status, note = 499, "caller_gone"
                    elif anthropic and not self._headers_sent and remaining_targets:
                        # A failed body read can still hand off before client headers.
                        upstream.bridge_failed = True
                        status, note = 0, PEER_AWAY
                    else:
                        raise
                finally:
                    peer.leave(extra_weight, is_giant=is_giant)
                    reserved = None
                if not upstream.delivered and self._caller_gone(upstream):
                    status, note = 499, "caller_gone"
                if note in (PEER_AWAY, PEER_AWAY_STREAM):
                    if note == PEER_AWAY_STREAM:
                        stream_handoffs += 1
                        self.capture_info["stream_handoffs"] = stream_handoffs
                    tried_targets.add(target_key)
                    skipped.append(peer.name)
                    if anthropic and upstream.bridge_failed:
                        # Promote just the best untried alternate host. Preserve the
                        # original load order among all remaining aliases.
                        for i, (_, next_key) in enumerate(targets):
                            if (next_key in remaining_targets
                                    and urlsplit(next_key[0]).hostname != urlsplit(base).hostname):
                                targets.insert(0, targets.pop(i))
                                break
                    continue
                if len(self.config.fusion_peers) > 1:
                    self.capture_info["fusion_peer"] = peer.name
                if skipped:
                    self.capture_info["peers_away"] = skipped
                if status == 200 and note is None and sub_path != "/messages/count_tokens":
                    self.config.remember_peer(key, peer.name)
                    if rollout_key is None and base_key is not None:
                        self.config.record_turn1_seed(base_key, peer.name)
                return status, note
            if self._caller_gone(upstream):
                return 499, "caller_gone"
            self.error(502, "fusion_unreachable", "No Fusion-MoA stack is configured", anthropic)
            return 502, "fusion_unreachable"
        finally:
            upstream.done.set()
            if reserved is not None:
                reserved.leave(extra_weight, is_giant=is_giant)

    def _relay_fusion(self, base, sub_path, body, requested, family, stream, anthropic, request_id,
                      upstream, allow_handoff=False, payload=None, *, strip_synthetic_usage=False,
                      allow_stream_handoff=False):
        headers = {"Content-Type": "application/json",
                   "Authorization": "Bearer local-backup-router",
                   "anthropic-version": self.headers.get("anthropic-version", "2023-06-01")}
        for key in ("anthropic-beta", "x-fusion-task-id", "Accept"):
            if self.headers.get(key):
                headers[key] = self.headers[key]
        if payload is None:
            payload = json.dumps(body, ensure_ascii=False).encode()

        # Wait out a backend that is briefly away instead of passing its error on, as long
        # as nothing has been sent to the caller yet. Two cases, both measured on 11-18:
        #   503 - $D/MAINTENANCE exists, i.e. a planned restart (2 s for the Gateway or the
        #         shim, 4-5 min for D12). Four requests died inside one 7-second window.
        #   502 / dead connection - D12 crashed and the Gateway cannot reach it. The
        #         _qsa_mqa_paged_kernel crash at 02:13 produced 487 such failures in six
        #         bursts, and because the queue is unlimited each one had first waited a
        #         median of 700 s. Those are the expensive ones.
        # watch_caller still aborts the moment the caller hangs up, so a wait is never held
        # against a client that already gave up, and the cap bounds the worst case.
        while not upstream.gone.is_set():
            conn = resp = None
            try:
                try:
                    conn, target = connect(base, sub_path, self.config.fusion_timeout)
                    # HTTPConnection may clear conn.sock after parsing Connection: close.
                    # Keep the socket used by the response file until this attempt ends.
                    if not upstream.attach(conn.sock) or self._caller_gone(upstream):
                        return 499, "caller_gone"
                    conn.request("POST", target, body=payload, headers=headers)
                    resp = conn.getresponse()
                except (OSError, http.client.HTTPException) as exc:
                    if self._caller_gone(upstream):
                        return 499, "caller_gone"
                    if allow_handoff:
                        upstream.bridge_failed = anthropic
                        return 0, PEER_AWAY
                    if (self.capture_info.get("traffic_class") == "over1m-bg"
                            or self.maintenance_waited >= MAINTENANCE_WAIT_SECONDS):
                        self.error(502, "fusion_unreachable",
                                   "Fusion-MoA is unreachable: %s" % type(exc).__name__, anthropic)
                        upstream.mark_delivered()
                        return 502, "fusion_unreachable"
                else:
                    if self._caller_gone(upstream):
                        return 499, "caller_gone"
                    upstream.bridge_failed = anthropic and 500 <= resp.status < 600
                    if ((resp.status == 500 or (upstream.bridge_failed and resp.status not in (502, 503, 504)))
                            and allow_handoff and allow_stream_handoff):
                        # Engine errors share the bounded pre-commit retry budget with SSE failures.
                        return 0, PEER_AWAY_STREAM
                    if resp.status in (429, 504) and allow_handoff:
                        return 0, PEER_AWAY
                    away = resp.status in (502, 503)
                    if away and allow_handoff:
                        return 0, PEER_AWAY
                    if (not away or self.capture_info.get("traffic_class") == "over1m-bg"
                            or self.maintenance_waited >= MAINTENANCE_WAIT_SECONDS):
                        return self._relay_fusion_response(
                            resp, requested, family, anthropic, request_id, upstream,
                            strip_synthetic_usage=strip_synthetic_usage,
                            allow_stream_handoff=allow_stream_handoff,
                        )
            finally:
                upstream.detach()
                if resp is not None:
                    try:
                        resp.close()
                    except OSError:
                        pass
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
            wait_started = time.monotonic()
            interrupted = upstream.gone.wait(MAINTENANCE_POLL_SECONDS)
            self.maintenance_waited += (
                time.monotonic() - wait_started if interrupted else MAINTENANCE_POLL_SECONDS
            )
            self.capture_info["maintenance_wait_seconds"] = round(self.maintenance_waited, 1)
        return 499, "caller_gone"

    def _relay_fusion_response(self, resp, requested, family, anthropic, request_id, upstream,
                               *, strip_synthetic_usage=False, allow_stream_handoff=False):
        fix = (lambda o: fix_anthropic_object(o, requested, family)) if anthropic else \
              (lambda o: fix_openai_object(o, requested, family, request_id))
        content_type = resp.getheader("Content-Type", "")
        # Preserve an HTTP queue rejection or engine failure even when labeled as a stream.
        if resp.status in (429, 500) or not content_type.startswith("text/event-stream"):
            data = resp.read()
            if self._caller_gone(upstream):
                return 499, "caller_gone"
            try:
                obj = json.loads(data)
                if resp.status == 200 and isinstance(obj, dict):
                    obj = fix(obj)
                    usage = _extract_usage(obj)
                    if usage is not None:
                        self.capture_info["usage"] = usage
                    reason = _extract_finish_reason(obj)
                    if reason is not None:
                        self.capture_info["finish_reason"] = reason
                    choices = obj.get("choices")
                    chat_response = ((isinstance(choices, list) and bool(choices))
                                     or (anthropic and isinstance(obj.get("content"), list)))
                    # A background length-only choice still carries billable usage.
                    # The sidecar retries only the affected extraction worker.
                    bg_length = (self.capture_info.get("traffic_class") == "over1m-bg"
                                 and isinstance(choices, list) and len(choices) == 1
                                 and isinstance(choices[0], dict) and choices[0].get("finish_reason") == "length")
                    if chat_response and not bg_length and not visible_output(obj):
                        # EMPTY_CONTENT (2026-11-27)：非流式的好处是正文已经全在手里、状态行
                        # 还没发出去，所以这里不用忍 —— 直接返回真错误码，中继不会记一笔
                        # 「成功」。只在确实是 chat 形状时判断，别碰 /v1/models。
                        if self._caller_gone(upstream):
                            return 499, "caller_gone"
                        try:
                            self.error(502, "api_error",
                                       "no usable output: the model produced only internal reasoning",
                                       anthropic)
                        except OSError:
                            upstream.cancel()
                            return 499, "caller_gone"
                        upstream.mark_delivered()
                        return 502, "empty_content"
                elif resp.status >= 400:
                    # INV_400：上游的错误正文也统一成 invalid_request_error，保留原 message
                    src = obj.get("error") if isinstance(obj, dict) else None
                    msg = src.get("message") if isinstance(src, dict) else None
                    if self.record_over1m_error(resp.status, msg):
                        return 400, "confirmed_overflow"
                    error_body = {"error": {"type": self.INVALID_KIND,
                                            "message": msg if msg else "invalid request"}}
                    if anthropic and isinstance(obj, dict) and "error" in obj:
                        error_body["type"] = obj.get("type", "error")
                    obj = error_body
                data = json.dumps(obj, ensure_ascii=False).encode()
            except ValueError:
                pass
            if upstream.gone.is_set():
                return 499, "caller_gone"
            try:
                if resp.status == 429 and self.capture_info.get("traffic_class") == "over1m-bg":
                    self.send_response(429, preserve_status=True)
                else:
                    self.send_response(resp.status)
                self.send_header("Content-Type", content_type or "application/json")
                self.send_header("Content-Length", str(len(data)))
                if resp.getheader("Retry-After"):
                    self.send_header("Retry-After", resp.getheader("Retry-After"))
                self.send_header("X-Fusion-Backup", "fusion-moa")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                upstream.cancel()
                return 499, "caller_gone"
            upstream.mark_delivered()
            return resp.status, None
        # SSE: rewrite every "data: {...}" line, pass everything else through.
        # The Gateway answers 200 before D12 has looked at the request, so a D12 rejection
        # (context too long, bad template) arrives as an error object inside a 200 stream and
        # aggregators book it as a success with 0 output tokens. Hold the status line until the
        # first data event (keep-alives are buffered); if that event is an error, answer with a
        # real HTTP error instead. OpenAI streams keep the timed fallback for their comments.
        def commit():
            self.send_response(resp.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Fusion-Backup", "fusion-moa")
            self.end_headers()
            for held in pending:
                self.wfile.write(held)
            self.wfile.flush()
            del pending[:]

        def reject_empty_output(*, preserve_status=False):
            if self._caller_gone(upstream):
                return 499, "caller_gone"
            if allow_stream_handoff:
                return 0, PEER_AWAY_STREAM
            self.error(502, "api_error", "upstream produced no output", anthropic,
                       preserve_status=preserve_status)
            upstream.mark_delivered()
            return 502, "empty_stream:no_output"

        pending, committed = [], False
        pending_event_line = b""
        hold_until = time.monotonic() + SSE_HOLD_SECONDS
        complete, broke, upstream_error = False, None, None
        saw_output = False        # EMPTY_CONTENT：见过公开正文或工具调用了吗
        skip_next_blank = False
        merged_usage = None
        # A stripped usage-only frame can arrive before headers are committed.
        stream_capture = {} if allow_stream_handoff else self.capture_info
        try:
            while True:
                try:
                    line = resp.readline()
                except (OSError, http.client.HTTPException) as exc:
                    broke = type(exc).__name__
                    break
                if upstream.gone.is_set():
                    if upstream.delivered:
                        break
                    return 499, "caller_gone"
                if not line:
                    break
                if skip_next_blank:
                    skip_next_blank = False
                    if line in (b"\n", b"\r\n"):
                        continue
                is_data = line.startswith(b"data:")
                # Discard an uncommitted named ping frame, including comments in the frame.
                if not committed and _is_sse_ping_event(pending_event_line):
                    if line in (b"\n", b"\r\n"):
                        pending_event_line = b""
                        continue
                    if not line.startswith(b"event:"):
                        continue
                    pending_event_line = b""
                if pending_event_line and not is_data:
                    if committed:
                        self.wfile.write(pending_event_line)
                    else:
                        pending.append(pending_event_line)
                    pending_event_line = b""
                if anthropic and line.startswith(b"event:"):
                    pending_event_line = line
                    continue
                if is_data:
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        complete = True
                        if not committed:
                            # EMPTY_DONE (2026-11-27)：终止符是唯一的 data 事件，一个 token
                            # 都没产出。和 NO_EMPTY_200 同一个道理 —— 200 一发出去中继就按
                            # 输入 token 记一笔成功，所以这里返回真错误码。
                            return reject_empty_output()
                        if not saw_output:
                            self.wfile.write(empty_answer_event(anthropic))
                    elif payload:
                        try:
                            obj = json.loads(payload)
                            if anthropic and not committed and _is_sse_ping_object(obj):
                                pending_event_line = b""
                                skip_next_blank = True
                                continue
                            if not saw_output and visible_output(obj):
                                saw_output = True
                            error = obj.get("error") if isinstance(obj, dict) else None
                            if isinstance(error, dict) and upstream_error is None:
                                upstream_error = str(error.get("message"))[:160]
                            if isinstance(error, dict) and not committed:
                                if self._caller_gone(upstream):
                                    return 499, "caller_gone"
                                code = error.get("code")
                                status = code if isinstance(code, int) and 400 <= code < 600 else 502
                                upstream.bridge_failed = anthropic and 500 <= status < 600
                                if allow_stream_handoff and (status in STREAM_HANDOFF_STATUSES or upstream.bridge_failed):
                                    return 0, PEER_AWAY_STREAM
                                self.capture_info.update(stream_capture)
                                kind = "invalid_request_error" if status < 500 else "api_error"
                                if self.record_over1m_error(status, error.get("message")):
                                    return 400, "confirmed_overflow"
                                self.error(status, kind, str(error.get("message")), anthropic)
                                upstream.mark_delivered()
                                return status, "upstream_error:%s" % upstream_error
                            if anthropic and isinstance(obj, dict) and obj.get("type") == "message_stop":
                                complete = True
                                if not committed:
                                    return reject_empty_output(preserve_status=True)
                                if not saw_output:
                                    self.wfile.write(empty_answer_event(anthropic))
                            fixed = fix(obj)
                            usage = _extract_usage(fixed)
                            if usage is not None:
                                if anthropic and merged_usage is not None:
                                    merged_usage.update(usage)
                                else:
                                    merged_usage = dict(usage)
                                stream_capture["usage"] = dict(merged_usage)
                            reason = _extract_finish_reason(fixed)
                            if reason is not None:
                                stream_capture["finish_reason"] = reason
                            if not anthropic and strip_synthetic_usage:
                                if _is_usage_only_openai_chunk(fixed):
                                    stream_capture["synthetic_usage_stripped"] = True
                                    skip_next_blank = True
                                    continue
                                if isinstance(fixed, dict) and "usage" in fixed:
                                    fixed = dict(fixed)
                                    del fixed["usage"]
                            line = b"data: " + json.dumps(fixed, ensure_ascii=False).encode() + b"\n"
                        except ValueError:
                            pass
                    if pending_event_line:
                        line = pending_event_line + line
                        pending_event_line = b""
                if not committed:
                    pending.append(line)
                    if is_data or (not anthropic and time.monotonic() >= hold_until):
                        self.capture_info.update(stream_capture)
                        stream_capture = self.capture_info
                        commit()
                        committed = True
                        if complete:
                            upstream.mark_delivered()
                    continue
                self.wfile.write(line)
                if complete or line in (b"\n", b"\r\n"):
                    self.wfile.flush()
                if complete:
                    upstream.mark_delivered()
            if not upstream.delivered and self._caller_gone(upstream):
                return 499, "caller_gone"
            if not committed:
                if allow_stream_handoff:
                    upstream.bridge_failed = anthropic  # EOF/reset before any usable frame
                    return 0, PEER_AWAY_STREAM
                # NO_EMPTY_200：一个 token 都没产出就结束了。绝不能发 200 ——
                # 中继看到 200 + 空流会记成「成功的流式响应」并按输入 token 计费。
                detail = "upstream stream ended early (%s)" % (broke or "no terminator")
                self.error(502, "api_error", detail, anthropic, preserve_status=anthropic)
                upstream.mark_delivered()
                return 502, "empty_stream:%s" % (broke or "no_terminator")
            if pending_event_line:
                self.wfile.write(pending_event_line)
                if not complete:
                    self.wfile.write(b"\n")
            if not complete:
                # The upstream stream stopped early. Say so in-band; a silent end looks identical
                # to a finished answer to every SDK.
                detail = "upstream stream ended early (%s)" % (broke or "no terminator")
                err = {"type": "error", "error": {"type": "api_error", "message": detail}}
                prefix = b"event: error\n" if anthropic else b""
                self.wfile.write(prefix + b"data: " + json.dumps(err).encode() + b"\n\n")
            self.wfile.flush()
            upstream.mark_delivered()
        except OSError:
            if not upstream.delivered:
                upstream.cancel()
                return 499, "caller_gone"
        if not complete:
            return resp.status, "truncated:%s" % (broke or "no_terminator")
        if upstream_error:
            return resp.status, "upstream_error:%s" % upstream_error
        if not saw_output:
            return resp.status, "empty_content"
        return resp.status, None


class Server(ThreadingHTTPServer):
    def close_listener(self):
        # serve_forever checks the shutdown flag *before* accepting the socket
        # that woke its selector. Closing with a queued connection sends RST.
        # Dispatch pending clients to the usual tracked workers, bounded by
        # the backlog so continued traffic cannot prevent a handoff.
        try:
            self.socket.setblocking(False)
            for _ in range(self.request_queue_size):
                if not select.select([self.socket], [], [], 0)[0]:
                    break
                self._handle_request_noblock()
        finally:
            self.socket.close()

    def server_bind(self):
        # SO_REUSEPORT, so a replacement process can bind 18043 while this one is still
        # listening. This is the only way a router restart stops rejecting callers: the
        # router cannot drain itself, so until now a restart had to kill first and bind
        # after, and every connection arriving in the gap was refused outright - the
        # 18:29 switch refused four. With this option the new process is already
        # accepting before the old one is asked to stop, so the handover refuses nothing
        # and the kernel simply spreads new connections over whichever is listening.
        # SO_REUSEADDR (on by default here) does not do this: it only covers a socket
        # left in TIME_WAIT, not one that is still LISTENing.
        # It takes effect from the NEXT restart: the running process does not have the
        # option set, so this one still has to kill before it binds.
        try:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except (AttributeError, OSError):
            pass   # kernel without it: restarts keep the old kill-then-bind gap
        # HTTPServer.server_bind() resolves socket.getfqdn(host). For 0.0.0.0 that is a DNS lookup
        # of the host name, which on peer-a (cluster search domains, no answer) takes 30 s, so
        # every restart left the backup port closed for 30 s. The name is never used.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


# HOT_RELOAD: a reload replaces this process rather than restarting it in place, so the
# outgoing process has to be ASKED to stop instead of killed. Without this handler SIGTERM
# killed it instantly and every request on it died mid-response, which left exactly one safe
# reload procedure: wait until nothing is in flight. Under steady traffic that never happens,
# because SO_REUSEPORT keeps handing the old process new connections too.
DRAIN_GRACE_SECONDS = 7200.0   # covers the gateway's 6900 s executor timeout; a single stuck
                               # connection must not pin the old process for ever


def _install_drain(server):
    """TERM/INT: stop accepting, let what is already running finish, then exit."""
    state = {"draining": False}

    def drain(signum, _frame):
        if state["draining"]:
            return                 # a second TERM must not start a second shutdown
        state["draining"] = True
        log(event="drain_start", signal=int(signum), grace=DRAIN_GRACE_SECONDS)
        # shutdown() blocks until serve_forever() returns, and this handler runs on the very
        # thread that is inside serve_forever(), so calling it here would deadlock.
        threading.Thread(target=server.shutdown, name="drain", daemon=True).start()

        def expire():
            time.sleep(DRAIN_GRACE_SECONDS)
            log(event="drain_timeout", grace=DRAIN_GRACE_SECONDS)
            os._exit(1)

        threading.Thread(target=expire, name="drain-timeout", daemon=True).start()

    signal.signal(signal.SIGTERM, drain)
    signal.signal(signal.SIGINT, drain)


def raise_nofile_limit(target=None):
    if resource is None:
        return None, None
    try:
        if target is None:
            target = int(os.environ.get("ROUTER_NOFILE_TARGET", "65535"))
        if target <= 0:
            return None, None
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (OSError, ValueError):
        return None, None
    desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
    if soft != resource.RLIM_INFINITY and soft < desired:
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
        except (OSError, ValueError):
            pass
        else:
            soft = desired
    return soft, hard


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                         "backup_router.json"))
    args = parser.parse_args()
    config = Config(args.config)
    Handler.config = config
    # Default backlog is 5; a burst of fallback traffic would be refused at the socket instead
    # of queued, which looks to the caller like the backup is down too.
    ThreadingHTTPServer.request_queue_size = int(os.environ.get("ROUTER_LISTEN_BACKLOG", "1024"))
    raise_nofile_limit()
    server = Server((config.host, config.port), Handler)
    # HOT_RELOAD: daemon_threads=True killed every worker the instant the interpreter went
    # away, so a reload truncated whatever was mid-response - a long SSE stream died in the
    # middle. Non-daemon workers plus block_on_close make server_close() wait for them.
    server.daemon_threads = False
    server.block_on_close = True
    _install_drain(server)
    log(event="start", listen="%s:%d" % (config.host, config.port), fusion=config.fusion_openai,
        models=sorted({n for n, _ in config.models.values()}),
        drain_grace=DRAIN_GRACE_SECONDS)
    config.start_kv_metrics_poller()
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        # During a drain, close the listening socket before waiting on workers so
        # SO_REUSEPORT sends new connections to the replacement process immediately.
        try:
            server.close_listener()
        except OSError:
            pass
        config.stop_kv_metrics_poller()
        server.server_close()  # block_on_close: waits here for the in-flight requests
    flush_captures(timeout=10.0)
    log(event="stopped")


if __name__ == "__main__":
    main()
