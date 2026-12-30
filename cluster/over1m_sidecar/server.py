"""Loopback-only rescue service. Run with python3 -m over1m_sidecar.server."""
from contextvars import ContextVar
from dataclasses import replace
import ctypes
import gc
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import select
import socket
import stat
import sys
import threading
import time
from urllib.parse import urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "over1m_sidecar"

from .classifier import classify_request, estimate_messages, tier_for, validate_messages
from .config import Config, Over1MRescueError
from .pipeline import cost, transform
from .strategy_router import execute_universal
from .universal_common import client_options, input_cost
from .validation import validate_contract, validate_final
from .protocol import completion, dumps, events, openai_request
from .tier2_moa_rlm import (ArtifactIndexCache, ModalityMoAExecutor, RLMWorkspaceLoop,
                            Cancellation, check_time, current_batch, parallel_map, sum_usage, unpack)

current_tier = ContextVar("current_tier", default="green")

STRATEGY = {"T0": "native", "S1": "batch-judge", "S3": "tool-images", "S4": "table-tsv",
            "S5": "source-filter", "S7": "citation-selection", "S8": "observation-masking"}


def _router_key(base, key_file):
    """Only the fixed local router may receive the service credential."""
    if base.rstrip("/") != "http://127.0.0.1:18043/v1":
        raise Over1MRescueError("Authenticated upstream must be the loopback router")
    try:
        fd = os.open(key_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or stat.S_IMODE(info.st_mode) != 0o600):
                raise ValueError()
            with os.fdopen(fd, "rb", closefd=False) as source:
                raw = source.read((1 << 20) + 1)
        finally:
            os.close(fd)
        if len(raw) > 1 << 20:
            raise ValueError()
        key = raw.decode().strip()
        if key.startswith("{"):
            keys = json.loads(key)["api_keys"]
            if not isinstance(keys, list):
                raise ValueError()
            key = keys[0]
        if not isinstance(key, str) or not 0 < len(key) <= 4096 or not all("!" <= ch <= "~" for ch in key):
            raise ValueError()
        return key
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        raise Over1MRescueError("Invalid upstream credential file") from None


def matched_stop(choice, body):
    reason = choice.get("stop_reason")
    stops = body.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    return choice.get("stop_sequence") or (reason if reason in stops else None)


def _rss_mib():
    try:
        with open("/proc/self/statm", "r") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / (1 << 20), 1)
    except (OSError, IndexError, ValueError):
        return None


# glibc can retain freed worker arenas long after Python drops the last reference.
_trim = getattr(ctypes.CDLL(None), "malloc_trim", None) if sys.platform == "linux" else None


def _reclaim():
    gc.collect()
    if _trim:
        _trim(0)


def upstream(base, timeout, messages, *, _cancel=None, **options):
    batch = current_batch.get()
    owners = [owner for owner in (_cancel, batch) if owner is not None]
    deadline = time.monotonic() + timeout
    url = urlsplit(base.rstrip("/"))
    if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        raise Over1MRescueError("Invalid upstream base URL")
    headers = {"Content-Type": "application/json", "X-Fusion-Over1M-No-Rescue": "1",
               "X-Fusion-Traffic-Class": "over1m-bg", "X-Fusion-Over1M-Tier": current_tier.get()}
    key_file = options.pop("_api_key_file", "")
    if key_file:
        headers["Authorization"] = "Bearer " + _router_key(base, key_file)
    client = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    conn = client(url.hostname, url.port, timeout=timeout)
    timer = sock = None
    try:
        path = (url.path or "/v1") + "/chat/completions"
        data = dumps(dict(options, messages=messages, stream=False)).encode()
        if any(owner.cancelled for owner in owners):
            raise Over1MRescueError("Request cancelled")
        conn.timeout = check_time(deadline)
        conn.connect()
        sock = conn.sock
        for owner in owners:
            owner.register(sock)

        def expire():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

        timer = threading.Timer(check_time(deadline), expire)
        timer.daemon = True
        timer.start()
        conn.request("POST", path, data, headers)
        del data
        response = conn.getresponse()
        try:
            if response.status != 200:
                reason = "Upstream busy shed" if response.status == 429 else "Upstream rejected rescue"
                if batch:
                    batch.cancel(reason, exclude=sock)
                # A slow error body must not delay the batch until the full deadline.
                timer.cancel()
                timer = threading.Timer(min(.25, check_time(deadline)), expire)
                timer.daemon = True
                timer.start()
                try:
                    response.read(65536)
                except (OSError, http.client.HTTPException):
                    pass
                raise Over1MRescueError(reason)
            limit = 16 * 1024 * 1024
            raw = response.read(limit + 1)
            if len(raw) > limit or (isinstance(response.length, int) and response.length):
                raise Over1MRescueError("Invalid upstream response size")
            try:
                return json.loads(raw)
            except (ValueError, RecursionError):
                raise Over1MRescueError("Invalid upstream JSON response") from None
        finally:
            response.close()
    finally:
        if timer:
            timer.cancel()
        if sock is not None:
            for owner in owners:
                owner.release(sock)
        conn.close()


class Sidecar(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, config, llm_call=None, port=18049):
        self.config = config
        self.llm_call = llm_call
        self.cache = ArtifactIndexCache(config.cache_max_items, config.cache_ttl_seconds)
        self.slots = threading.BoundedSemaphore(config.max_concurrent)
        self.lock = threading.Lock()
        self.stats = dict(active=0, completed=0, rejected=0, errors=0)
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        # socketserver's default traceback can include addresses and request data.
        # Handler._logged emits the sole redacted terminal record.
        pass

    def count(self, key, delta=1):
        with self.lock:
            self.stats[key] += delta

    def run(self, raw, anthropic, mode, proven, deadline, publish, cancel=None):
        return self._run(json.loads(raw), anthropic, mode, proven, deadline, publish, cancel)

    def _run(self, body, anthropic, mode, proven, deadline, publish, cancel, metrics=None):
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
            raise Over1MRescueError("Expected chat messages")
        if anthropic:
            body = openai_request(body)
        messages = body["messages"]
        pool_tier = current_tier.get()
        cfg = self.config
        if pool_tier == "yellow":
            cfg = replace(cfg, max_fanout=min(2, cfg.max_fanout))
        universal = mode != "legacy" and (cfg.universal_mode or mode in ("auto", "mapreduce", "hybrid"))
        validate_messages(messages, defer_images=universal)
        validate_contract(body)
        model = body["model"]
        if not isinstance(model, str) or not model.strip() or body.get("n", 1) != 1:
            raise Over1MRescueError("Expected one completion and a model")
        original = proven or estimate_messages(messages)
        if metrics is not None:
            metrics["orig_tokens_est"] = original
        if not self.llm_call and not cfg.upstream_base_url:
            raise Over1MRescueError("No configured upstream")
        if mode not in ("", "auto", "legacy", "rlm", "mapreduce", "hybrid"):
            raise Over1MRescueError("Invalid rescue mode")
        if mode == "legacy" and not cfg.enable_specialized_plugins:
            raise Over1MRescueError("Legacy plugins disabled")

        def dispatch(job, **options):
            if cancel and cancel.cancelled:
                raise Over1MRescueError("Request cancelled")
            remaining = check_time(deadline)
            if cfg.disable_moa:
                options["metadata"] = {"moa": {"enabled": False}}
            if metrics is not None:
                batch = current_batch.get()
                with self.lock:
                    metrics["calls"] += 1
                    if batch and batch.shards:
                        metrics["shards"] += 1
            if self.llm_call:
                return self.llm_call(job, **options)
            return upstream(cfg.upstream_base_url, remaining, job, _cancel=cancel, _api_key_file=cfg.upstream_api_key_file, **options)

        def ready(strategy, stats):
            if metrics is not None and stats.get("invalid_images"):
                metrics["invalid_images"] = stats["invalid_images"]
            native = strategy == "universal_prepass_native"
            headers = {"Tier": "T1" if native else "T2", "Subtype": "universal",
                       "Strategy": strategy.replace("_", "-"), "Workers": 1 if native else cfg.max_fanout,
                       "Orig-Tokens-Est": original, "Omitted-Images": stats["omitted_images"]}
            publish(("ready", bool(body.get("stream")), headers))

        prepared = None
        if universal:
            if (cfg.enable_specialized_plugins and mode in ("", "auto") and "T1" in cfg.rescue_tiers
                    and not any(isinstance(m.get("content"), list) and any(
                        p.get("type") in ("image", "image_url") for p in m["content"]) for m in messages)):
                subtype = classify_request(body, original)
                if tier_for(subtype) == "T1":
                    try:
                        candidate = transform(messages, subtype, cfg.target_max_tokens)
                        if all(input_cost(job, body) < cfg.target_max_tokens for job in candidate.jobs):
                            prepared = candidate
                    except Over1MRescueError:
                        pass  # Structural fast path inapplicable. No upstream has run.
            if prepared is None:
                result, _ = execute_universal(body, cfg, dispatch, deadline, mode or "auto", on_ready=ready, tier=pool_tier)
                message, usage = unpack(result, allow_tools=True)
                finish = result["choices"][0].get("finish_reason") or "stop"
                choice = result["choices"][0]
                return completion(model, message, usage, anthropic, finish,
                                  matched_stop(choice, body))
        else:
            subtype = classify_request(body, original)
        code = subtype[:2]
        tier = tier_for(subtype)
        if tier != "T0" and tier not in cfg.rescue_tiers:
            raise Over1MRescueError("Rescue tier disabled")
        common = client_options(body) if tier != "T2" else {
            k: body[k] for k in ("model", "max_tokens", "max_completion_tokens",
                                 "temperature", "top_p", "seed") if k in body}

        def call(job, **kwargs):
            if tier != "T0" and cost(job) >= cfg.target_max_tokens:
                raise Over1MRescueError("Planned input exceeds target")
            return dispatch(job, **{**common, **kwargs})

        strategy = STRATEGY.get(code, "modality-moa")
        workers = 1
        if tier == "T2":
            bundle = self.cache.get_or_parse(messages)
            if mode == "rlm":
                strategy = "rlm"
                loop = RLMWorkspaceLoop(call)
            else:
                executor = ModalityMoAExecutor(call, cfg.max_fanout)
                plan = executor.plan(bundle)
                workers = len(plan.shards)
        elif tier != "T0":
            prepared = prepared or transform(messages, subtype, cfg.target_max_tokens)
            workers = min(cfg.max_fanout, len(prepared.jobs))
        check_time(deadline)
        headers = {"Tier": tier, "Subtype": subtype, "Strategy": strategy,
                   "Workers": workers, "Orig-Tokens-Est": original}
        publish(("ready", bool(body.get("stream")), headers))
        finish = "stop"
        stop_sequence = None
        if tier == "T2":
            if mode == "rlm":
                text, usage = loop.run(bundle, deadline)
            else:
                text, usage = executor.run(bundle, deadline, plan=plan)
            message = dict(role="assistant", content=text)
        elif code == "S1" and prepared is not None:
            results = parallel_map(lambda job: unpack(call(job)), prepared.jobs, workers, deadline, shards=True)
            text = prepared.combine([m["content"] for m, _ in results])
            message = dict(role="assistant", content=text)
            usage = sum_usage([u for _, u in results])
        else:
            result = call(prepared.jobs[0] if prepared is not None else messages)
            message, usage = unpack(result, allow_tools=True)
            usage = sum_usage([usage])
            finish = result["choices"][0].get("finish_reason") or "stop"
            choice = result["choices"][0]
            stop_sequence = matched_stop(choice, body)
        message = validate_final(message, body, finish)
        check_time(deadline)
        return completion(model, message, usage, anthropic, finish, stop_sequence)


_ERROR_CODES = {
    "Fixed instructions, tools and task exceed target": "fixed_exceeds_target",
    "Invalid or unsupported response schema": "schema_unsupported",
    "Unknown required function": "tool_choice_invalid",
    "Invalid tool choice": "tool_choice_invalid",
    "Duplicate JSON member": "duplicate_json_member",
    "Invalid upstream JSON response": "invalid_upstream_json",
    "No workspace progress for two turns. Try a different segment or query.": "rlm_stalled",
    "No workspace calculation succeeded": "rlm_calc_failed",
    "Sub-reader fanout exceeded": "rlm_sub_budget",
    "Sub-reader input or token budget exceeded": "rlm_sub_budget",
    "Sub-reader reported usage exceeds token budget": "rlm_sub_budget",
    "Sub-reader budget exhausted": "rlm_sub_budget",
    "Too many workspace calls": "rlm_too_many_calls",
    "Workspace tool limit reached": "rlm_too_many_calls",
    "Unknown workspace tool": "rlm_unknown_tool",
    "Workspace segment limit exceeded": "rlm_segment_limit",
    "Map worker truncated with empty output": "map_truncated",
    "Evidence reduction did not converge": "map_no_converge",
    "Evidence reduction limit reached": "map_no_converge",
    "Source references exceed reduction budget": "map_budget_exceeded",
    "Insufficient context for extraction": "map_budget_exceeded",
    "Insufficient context for shard": "map_budget_exceeded",
    "Insufficient space for verification status": "map_budget_exceeded",
    "Planned input exceeds target": "map_budget_exceeded",
    "Unavailable prompt tokenizer": "tokenizer_unavailable",
    "Unable to verify fixed prompt cost": "tokenizer_unavailable",
    "Upstream busy shed": "upstream_busy_shed",
    "Upstream rejected rescue": "upstream_rejected",
    "Invalid upstream response size": "upstream_size_invalid",
    "Truncated upstream answer": "truncated",
    "Parallel worker failed": "worker_failed",
    "Deadline exceeded": "deadline",
    "Request cancelled": "cancelled",
    "Unsupported universal strategy": "strategy_unsupported",
    "Invalid rescue mode": "mode_invalid",
    "Legacy plugins disabled": "plugins_disabled",
    "Rescue tier disabled": "tier_disabled",
    "Unable to start request": "worker_failed",
    "Invalid rescue request or failed upstream": "rescue_failed",
    **dict.fromkeys(("Authenticated upstream must be the loopback router", "Invalid upstream credential file",
                     "Invalid upstream base URL", "No configured upstream"), "upstream_config_invalid"),
    **dict.fromkeys(("Expected chat messages", "Expected one completion and a model",
                     "Invalid body length", "Incomplete body"), "invalid_request"),
    **dict.fromkeys(("Invalid upstream content", "Unmatched reasoning tag", "Unclosed reasoning tag",
                     "Empty upstream answer", "Unexpected tool calls", "Unauthorized tool call",
                     "Invalid tool arguments", "Missing required tool call", "Expected JSON object",
                     "Response violates schema", "Missing concrete verdicts",
                     "Missing upstream answer or usage"), "final_invalid"),
}


def _error_code(exc):
    # Only emit fixed labels. Exception text may include untrusted data.
    if isinstance(exc, Over1MRescueError):
        return _ERROR_CODES.get(str(exc), "rescue_error")
    if isinstance(exc, TimeoutError):
        return "deadline"
    if isinstance(exc, (OSError, http.client.HTTPException)):
        return "transport_error"
    return "invalid_request" if isinstance(exc, ValueError) else "internal_error"


class Handler(BaseHTTPRequestHandler):
    server: Sidecar

    def log_message(self, *args):
        pass

    def send_json(self, status, value, headers=None):
        data = dumps(value).encode()
        self.start(status, headers, len(data))
        self.wfile.write(data)

    def start(self, status, headers, size=None):
        self._status = status
        self.send_response(status)
        self.send_header("Content-Type", "application/json" if size is not None else "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        if size is not None:
            self.send_header("Content-Length", str(size))
        for key, value in (headers or {}).items():
            self.send_header("X-Fusion-Over1M-" + key, str(value))
        self.end_headers()
        self.close_connection = True

    def do_GET(self):
        self._logged(self._get)

    def do_POST(self):
        self._logged(self._post)

    def _logged(self, handle):
        begin = time.monotonic()
        protocol = {"/v1/messages": "anthropic", "/v1/chat/completions": "openai",
                    "/health": "health", "/stats": "stats"}.get(self.path, "unknown")
        self._status = 0
        size = self.headers.get("Content-Length", "")
        count = self.headers.get("X-Fusion-Over1M-Orig-Tokens-Est", "")
        metrics = dict(protocol=protocol, strategy="none", calls=0, shards=0, error_code="",
                       req_bytes=int(size) if len(size) <= 12 and size.isdecimal() else 0,
                       orig_tokens_est=int(count) if len(count) <= 12 and count.isdecimal() else 0)
        try:
            handle(metrics)
        except Exception as exc:
            metrics["error_code"] = _error_code(exc)
            raise
        finally:
            status = self._status
            outcome = ("busy" if status == 429 else "ok" if status == 200 and not metrics["error_code"]
                       else "rejected" if status in (400, 404) else "error")
            with self.server.lock:
                active = self.server.stats["active"]
            metrics.update(ts_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           status=status, outcome=outcome, active=active, rss_mib=_rss_mib(),
                           wall_s=round(time.monotonic() - begin, 4))
            try:
                sys.stderr.write(dumps(metrics) + "\n")
                sys.stderr.flush()
            except OSError:
                pass

    def _get(self, metrics):
        if self.path == "/health":
            return self.send_json(200, {"status": "ok", "tiers": self.server.config.rescue_tiers})
        if self.path == "/stats":
            with self.server.lock:
                stats = dict(self.server.stats)
            return self.send_json(200, dict(stats, cache_hits=self.server.cache.hits,
                                            cache_misses=self.server.cache.misses))
        self.send_json(404, {"error": "Unknown endpoint"})

    def _post(self, metrics):
        server = self.server
        anthropic = self.path == "/v1/messages"
        if not anthropic and self.path != "/v1/chat/completions":
            return self.send_json(404, {"error": "Unknown endpoint"})
        if not server.slots.acquire(False):
            server.count("rejected")
            return self.send_json(429, {"error": {"message": "Rescue busy"}})
        server.count("active")
        deadline = time.monotonic() + server.config.deadline_seconds
        output: queue.Queue = queue.Queue()
        mode = self.headers.get("X-Fusion-Over1M-Mode", "").lower()

        cancel = Cancellation()
        received = threading.Event()

        def release():
            server.count("active", -1)
            server.slots.release()

        def work():
            tier = self.headers.get("X-Fusion-Over1M-Tier", "").strip().lower()
            token = current_tier.set("yellow" if tier == "yellow" else "green")
            try:
                size = metrics["req_bytes"]
                if not 0 < size <= 256 * 1024 * 1024 or self.headers.get("Transfer-Encoding"):
                    raise Over1MRescueError("Invalid body length")
                self.connection.settimeout(check_time(deadline))
                raw = self.rfile.read(size)
                if len(raw) != size:
                    raise Over1MRescueError("Incomplete body")
                received.set()
                body = json.loads(raw)
                raw = None
                result = server._run(body, anthropic, mode, metrics["orig_tokens_est"],
                                     deadline, output.put, cancel, metrics)
                terminal = ("result", result)
            except Exception as exc:
                terminal = ("error", _error_code(exc))
            finally:
                current_tier.reset(token)
                raw = body = None
                try:
                    if received.is_set() and metrics["req_bytes"] >= 4 << 20:
                        _reclaim()
                finally:
                    release()
            output.put(terminal)

        stream = False
        headers: dict = {}
        started = False
        try:
            try:
                threading.Thread(target=work, daemon=True).start()
            except Exception:
                release()
                raise Over1MRescueError("Unable to start request") from None

            while True:
                try:
                    event = output.get(timeout=min(.1, check_time(deadline)))
                except queue.Empty:
                    # Do not race the worker's read of the incoming request.
                    if received.is_set() and select.select([self.connection], [], [], 0)[0]:
                        if not self.connection.recv(1, socket.MSG_PEEK):
                            raise ConnectionResetError
                    continue
                if event[0] == "ready":
                    _, stream, headers = event
                    metrics["strategy"] = headers["Strategy"]
                    continue
                if event[0] == "error":
                    metrics["error_code"] = event[1]
                    raise Over1MRescueError("Invalid rescue request or failed upstream")
                # All parsing, validation and frame serialization must finish before 200.
                result = event[1]
                data = ("".join(events(result, anthropic)) if stream else dumps(result)).encode()
                self.connection.settimeout(check_time(deadline))
                started = True
                self.start(200, headers, None if stream else len(data))
                self.connection.settimeout(check_time(deadline))
                self.wfile.write(data)
                self.wfile.flush()
                server.count("completed")
                return
        except (ValueError, TypeError, KeyError, RecursionError, OSError) as exc:
            metrics["error_code"] = metrics["error_code"] or _error_code(exc)
            cancel.cancel()
            server.count("errors")
            if started:
                return
            error: dict = {"error": {"message": "Rescue unavailable or invalid response",
                               "type": "invalid_request_error"}}
            if anthropic:
                error["type"] = "error"
            try:
                if hasattr(self, "connection"):
                    if not received.is_set():
                        self.connection.shutdown(socket.SHUT_RD)
                    self.connection.settimeout(1)
                self.send_json(400, error)
            except OSError:
                self.close_connection = True


if __name__ == "__main__":
    with Sidecar(Config.from_env()) as service:
        service.serve_forever()
