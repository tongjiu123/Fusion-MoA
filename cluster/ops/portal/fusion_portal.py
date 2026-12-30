#!/usr/bin/env python3
"""Fusion-MOA v0.9.4.8 portal.

One stdlib-only program (Python >= 3.8) that serves the demo page and acts as
the single external entry in front of the loopback-only Gateway (OpenAI Chat
Completions) and Claude bridge (Anthropic Messages).

  GET  /                          demo page (index.html next to this file)
  GET  /health                    -> gateway GET /health            (always open)
  GET  /v1/models                 -> gateway GET /v1/models
  POST /v1/chat/completions       -> gateway (SSE relayed chunk by chunk)
  POST /v1/messages               -> Claude bridge (SSE relayed chunk by chunk)
  POST /v1/messages/count_tokens  -> Claude bridge
  GET  /portal/status             gateway health + backend /v1/models probes
  GET  /portal/trace              allowlisted gateway trace rows for one task id
  GET  /portal/records            the completed-results JSON (--records), re-read per request

With --api-keys every /v1/* and /portal/* request needs
"Authorization: Bearer <key>" or "x-api-key: <key>".  Client credentials are
never forwarded upstream.  Bodies and keys are never logged.

POST bodies must be Content-Type application/json (415 otherwise).  Without
--api-keys (loopback only) the portal also refuses Host headers that are not
loopback names (DNS rebinding) and cross-origin POSTs; --allowed-host NAME
adds a name to that allowlist.
"""

import argparse
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
import re
import selectors
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

PORTAL_VERSION = "1.0"
MAX_BODY_BYTES = 200 * 1024 * 1024
TRACE_TAIL_BYTES = 8 * 1024 * 1024
CONNECT_TIMEOUT = 10.0
READ_TIMEOUT = 7200.0
PROBE_TIMEOUT = 5.0
STATUS_CACHE_SECONDS = 3.0
DEPLOY_DIR = os.environ.get("FUSION_DEPLOY_DIR", "/opt/fusion-moa")
INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
MAX_RECORDS_BYTES = 16 * 1024 * 1024

DEFAULT_GATEWAY = os.environ.get("FUSION_PORTAL_GATEWAY", "http://127.0.0.1:19036")
DEFAULT_BRIDGE = os.environ.get("FUSION_PORTAL_BRIDGE", "http://127.0.0.1:19037")
DEFAULT_TRACE = os.environ.get("FUSION_PORTAL_TRACE", os.path.join(DEPLOY_DIR, "gateway-runs", "gateway.jsonl"))
DEFAULT_BACKENDS = (
    "D12=http://127.0.0.1:19390,D16=http://127.0.0.1:19392,"
    "D9=http://127.0.0.1:19393,D13=http://127.0.0.1:19394"
)

# Response headers copied from upstream (lower-case).  Everything else
# (e.g. LiteLLM x-litellm-* headers that name internal endpoints) is dropped.
RELAY_HEADERS = ("content-type", "x-fusion-moa-version", "retry-after")
RELAY_HEADER_PREFIX = "x-moa-"
BRIDGE_PASS_HEADERS = ("anthropic-version", "anthropic-beta", "x-fusion-task-id")

# Gateway trace allowlist (see README).  Leaves must be JSON scalars.
TRACE_TOP_FIELDS = ("elapsed_seconds", "mode", "stall_reason", "executor_status_code")
TRACE_STATUS_OBJECTS = ("analyst", "recovery", "output_contract_recovery")
TRACE_COLLECTIVE_FIELDS = (
    "trigger", "status", "strategy", "elapsed_seconds", "budget_seconds", "request_count",
)
TRACE_PROPOSAL_FIELDS = ("elapsed_seconds", "finish_reason", "content_chars")
TRACE_CANDIDATE_FIELDS = (
    "actor", "role", "model", "status", "elapsed_seconds", "finish_reason", "content_chars",
)
TRACE_USAGE_FIELDS = ("prompt_tokens", "completion_tokens")
TRACE_MAX_STRING = 120
TRACE_MAX_CANDIDATES = 16

# Same rule as the gateway's v0948_next/task_identity.py, so that a caller id
# that is not path-safe still matches the internal id written to the trace.
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")

# Strict framing: no sign, "0x", "_" or non-ASCII digits (int() accepts those).
_CHUNK_SIZE_PATTERN = re.compile(rb"[0-9A-Fa-f]{1,8}")
_CONTENT_LENGTH_PATTERN = re.compile(r"[0-9]{1,18}")
# Log only printable ASCII; everything else (ESC, DEL, latin-1, backslash) as \xNN.
_LOG_UNSAFE = re.compile(r"[^\x21-\x5b\x5d-\x7e]")

_log_lock = threading.Lock()


def log_line(text):
    with _log_lock:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()


def log_safe(text, limit=300):
    text = (text or "")[:limit]
    return _LOG_UNSAFE.sub(lambda m: "\\x%02x" % ord(m.group()), text) or "-"


def host_header_name(value):
    """Lower-case host name of a Host header value: '[::1]:80' -> '::1'."""
    value = value.strip().lower()
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end > 0 else value
    if value.count(":") == 1:
        return value.split(":", 1)[0]
    return value


def utc_now():
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (now.microsecond // 1000)


def internal_task_id(external):
    external = external.strip()
    if _TASK_ID_PATTERN.match(external):
        return external
    digest = hashlib.sha256(external.encode("utf-8")).hexdigest()[:16]
    prefix = re.sub(r"[^A-Za-z0-9_.:-]+", "-", external).strip(".-:")
    prefix = prefix[:120].rstrip(".-:")
    return "%s-%s" % (prefix or "task", digest)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


class Upstream(object):
    """A parsed http(s)://host:port[/prefix] base URL."""

    def __init__(self, url):
        parts = urlsplit(url.strip())
        if (parts.scheme not in ("http", "https") or not parts.hostname or
                parts.username is not None or parts.query or parts.fragment):
            raise ValueError("expected http(s)://host:port[/prefix] without credentials or query")
        self.url = url.strip().rstrip("/")
        self.scheme = parts.scheme
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else 80)
        self.prefix = parts.path.rstrip("/")

    def connection(self, timeout):
        if self.scheme == "https":
            return http.client.HTTPSConnection(self.host, self.port, timeout=timeout)
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)


def parse_backends(spec):
    backends = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError("backend entries look like NAME=http://host:port, got %r" % item)
        name, url = item.split("=", 1)
        name = name.strip()
        url = url.strip().rstrip("/")
        if url.endswith("/v1"):
            url = url[: -len("/v1")]
        if not name:
            raise ValueError("backend name missing in %r" % item)
        backends.append((name, Upstream(url)))
    return backends


def load_api_keys(path):
    """Return [(name, sha256(key))].  Format: one key per line, optional name:key."""
    with open(path, "r", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    keys = []
    seen = set()
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            name, key = line.split(":", 1)
            name, key = name.strip(), key.strip()
        else:
            name, key = "key%d" % (len(keys) + 1), line
        if not key:
            raise ValueError("line %d: empty key" % number)
        if not name or re.search(r"\s", name):
            raise ValueError("line %d: key name must be non-empty without spaces" % number)
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        if digest in seen:
            raise ValueError("line %d: duplicate key" % number)
        seen.add(digest)
        if len(key) < 16:
            log_line("warning: key %r is shorter than 16 characters" % name)
        keys.append((name, digest))
    if not keys:
        raise ValueError("no keys found")
    try:
        mode = os.stat(path).st_mode
        if mode & 0o077:
            log_line("warning: key file is readable by group/others; run chmod 600 on it")
    except OSError:
        pass
    return keys


def is_loopback_host(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


class PortalConfig(object):
    def __init__(self, args):
        self.gateway = Upstream(args.gateway)
        self.bridge = Upstream(args.bridge)
        self.trace_path = args.trace
        self.upstream_key = "local-portal"  # Placeholder for unauthenticated loopback services.
        key_path = os.environ.get("FUSION_PORTAL_UPSTREAM_KEY_FILE")
        if key_path:
            with open(key_path, encoding="utf-8") as handle:
                self.upstream_key = handle.read().strip()
            if not self.upstream_key or not self.upstream_key.isascii() or not self.upstream_key.isprintable():
                raise ValueError("expected a single upstream credential")
        self.records_path = args.records
        self.backends = parse_backends(args.backends)
        self.keys = load_api_keys(args.api_keys) if args.api_keys else None
        self.allowed_hosts = set(
            host_header_name(name) for name in (args.allowed_host or []) if name.strip())
        self.status_cache = None
        self.status_lock = threading.Lock()
        self.status_refreshing = False
        self.status_ready = None

    @property
    def auth(self):
        return self.keys is not None

    def match_key(self, presented):
        """Constant-time match against every configured key; returns its name."""
        given = hashlib.sha256(presented.encode("utf-8")).digest()
        found = None
        for name, digest in self.keys:
            if hmac.compare_digest(given, digest) and found is None:
                found = name
        return found


# --------------------------------------------------------------------------
# Trace projection
# --------------------------------------------------------------------------


def _scalar(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value[:TRACE_MAX_STRING]
    if value is None or isinstance(value, (bool, int)):
        return value
    raise TypeError


def _pick(source, fields):
    out = {}
    if not isinstance(source, dict):
        return out
    for field in fields:
        if field in source:
            try:
                out[field] = _scalar(source[field])
            except TypeError:
                pass
    return out


def _with_usage(source, fields):
    out = _pick(source, fields)
    if isinstance(source, dict):
        usage = _pick(source.get("usage"), TRACE_USAGE_FIELDS)
        if usage:
            out["usage"] = usage
    return out


def project_trace_row(row):
    out = _pick(row, TRACE_TOP_FIELDS)
    for name in TRACE_STATUS_OBJECTS:
        sub = _pick(row.get(name), ("status",))
        if sub:
            out[name] = sub
    collective = row.get("collective")
    if isinstance(collective, dict):
        coll = _pick(collective, TRACE_COLLECTIVE_FIELDS)
        proposal = collective.get("proposal")
        if isinstance(proposal, dict):
            picked = _with_usage(proposal, TRACE_PROPOSAL_FIELDS)
            if picked:
                coll["proposal"] = picked
        candidates = collective.get("candidates")
        if isinstance(candidates, list):
            coll["candidates"] = [
                _with_usage(item, TRACE_CANDIDATE_FIELDS)
                for item in candidates[:TRACE_MAX_CANDIDATES]
                if isinstance(item, dict)
            ]
        out["collective"] = coll
    return out


def read_trace_rows(path, task_id, limit):
    wanted = internal_task_id(task_id)
    with open(path, "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        start = max(0, size - TRACE_TAIL_BYTES)
        handle.seek(start)
        data = handle.read(size - start)
    if start > 0:
        newline = data.find(b"\n")
        data = data[newline + 1:] if newline >= 0 else b""
    rows = []
    for raw in data.split(b"\n"):
        raw = raw.strip()
        if not raw or wanted.encode("utf-8") not in raw:
            continue
        try:
            row = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(row, dict) and row.get("task_id") == wanted:
            rows.append(project_trace_row(row))
    return rows[-limit:]


# --------------------------------------------------------------------------
# Client-disconnect watchdog
# --------------------------------------------------------------------------


class DisconnectWatch(object):
    """Watch the client socket while an upstream exchange is in flight.

    When the client closes its connection, shut down the upstream socket so
    the gateway sees the disconnect and cancels the work.
    """

    def __init__(self, client_sock):
        self.client_sock = client_sock
        self.upstream_sock = None
        self.disconnected = False
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="disconnect-watch")
        self._thread.daemon = True

    def start(self):
        self._thread.start()
        return self

    def attach(self, sock):
        with self._lock:
            self.upstream_sock = sock
            fire = self.disconnected
        if fire:
            self._kill_upstream()

    def stop(self):
        # Do not join: the thread notices within one select interval and only
        # ever peeks, so a late wake-up cannot disturb the next request.
        with self._lock:
            self.upstream_sock = None
        self._stop.set()

    def mark_disconnected(self):
        with self._lock:
            if self._stop.is_set():
                return
            already = self.disconnected
            self.disconnected = True
        if not already:
            self._kill_upstream()

    def _kill_upstream(self):
        with self._lock:
            sock = self.upstream_sock
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _run(self):
        selector = selectors.DefaultSelector()
        try:
            selector.register(self.client_sock, selectors.EVENT_READ)
        except (ValueError, OSError):
            selector.close()
            return
        try:
            while not self._stop.is_set():
                try:
                    ready = selector.select(0.5)
                except (OSError, ValueError):
                    self.mark_disconnected()
                    return
                if not ready or self._stop.is_set():
                    continue
                try:
                    peek = self.client_sock.recv(1, socket.MSG_PEEK)
                except (BlockingIOError, InterruptedError, socket.timeout):
                    continue
                except OSError:
                    peek = b""
                if not peek:
                    self.mark_disconnected()
                    return
                # Client sent more bytes (pipelining); keep watching slowly.
                self._stop.wait(0.5)
        finally:
            selector.close()


class ClientGone(Exception):
    pass


# --------------------------------------------------------------------------
# Request handler
# --------------------------------------------------------------------------


class PortalHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FusionPortal/" + PORTAL_VERSION
    sys_version = ""
    timeout = 300  # idle keep-alive / slow request read, not the upstream wait
    config = None  # set in main()

    # ---- plumbing -------------------------------------------------------

    def setup(self):
        BaseHTTPRequestHandler.setup(self)
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, fmt, *args):  # silence the default stderr access log
        pass

    def version_string(self):
        return self.server_version

    def send_response(self, code, message=None):
        self._status = code
        BaseHTTPRequestHandler.send_response(self, code, message)

    def _begin(self):
        self._status = 0
        self._started = time.monotonic()
        self._key_name = "-"
        self._note = ""
        self._body_consumed = False

    def _finish_log(self):
        elapsed_ms = int((time.monotonic() - self._started) * 1000)
        # No command means the request line did not parse; self.path may then
        # still hold the previous request's path on this connection.
        path = (getattr(self, "path", "") or "") if self.command else ""
        path = path.split("?", 1)[0].split("#", 1)[0]
        line = "%s %s %s %s %s %dms" % (
            utc_now(), self._key_name, log_safe(self.command), log_safe(path),
            self._status or "-", elapsed_ms,
        )
        if self._note:
            line += " " + self._note
        log_line(line)

    def _send_bytes(self, status, body, content_type, headers=None, close=False):
        # A request body we did not read (e.g. GET with Content-Length) must
        # not be parsed as the next request on this connection.
        close = close or self._has_unread_body()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in (headers or []):
            self.send_header(name, value)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_json(self, status, obj, headers=None, close=False):
        body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        hdrs = [("Cache-Control", "no-store")] + list(headers or [])
        self._send_bytes(status, body, "application/json; charset=utf-8", hdrs, close)

    def _has_unread_body(self):
        if self._body_consumed:
            return False
        length = (self.headers.get("Content-Length") or "").strip()
        return bool(self.headers.get("Transfer-Encoding")) or length not in ("", "0")

    def _send_error_json(self, status, error_type, message, headers=None):
        # Anthropic-style envelope that OpenAI clients also understand.
        close = self._has_unread_body()
        self._send_json(
            status,
            {"type": "error", "error": {"type": error_type, "message": message}},
            headers=headers,
            close=close,
        )

    def handle_expect_100(self):
        length = self.headers.get("Content-Length")
        problem = None
        if length is not None:
            length = length.strip()
            if not _CONTENT_LENGTH_PATTERN.fullmatch(length):
                problem = (400, "invalid_request", "invalid Content-Length")
            elif int(length) > MAX_BODY_BYTES:
                problem = (413, "request_too_large",
                           "request body exceeds %d bytes" % MAX_BODY_BYTES)
        if problem:
            self._begin()
            self._send_error_json(*problem)
            self._finish_log()
            return False
        return BaseHTTPRequestHandler.handle_expect_100(self)

    _PARSE_ERROR_MESSAGES = {
        400: "bad request",
        414: "request line too long",
        431: "request header fields too large",
        505: "HTTP version not supported",
    }

    def send_error(self, code, message=None, explain=None):
        """Answer request-line/header parse errors and methods without a do_*
        handler (TRACE, CONNECT, ...) with the JSON envelope and a log line."""
        self._begin()
        code = int(code)  # http.server passes HTTPStatus; Python < 3.11 logs its name
        if code == 501:  # unsupported method: same answer as any unknown route
            code, error_type = 404, "not_found"
            text = "no such route: %s %s" % (self.command, (self.path or "").split("?", 1)[0])
        else:
            error_type = "not_found" if code == 404 else "invalid_request"
            text = self._PARSE_ERROR_MESSAGES.get(code, "request rejected")
        if self.request_version == "HTTP/0.9":
            # An unparsable request line is not a real HTTP/0.9 request; send
            # a status line so the client can see the error code.
            self.request_version = "HTTP/1.0"
        try:
            self._send_json(code, {"type": "error", "error": {"type": error_type, "message": text}},
                            close=True)
        except OSError:
            self.close_connection = True
        self._finish_log()

    # ---- dispatch -------------------------------------------------------

    def do_GET(self):
        self._dispatch()

    def do_POST(self):
        self._dispatch()

    def do_HEAD(self):
        self._dispatch()

    def do_PUT(self):
        self._dispatch()

    def do_DELETE(self):
        self._dispatch()

    def do_PATCH(self):
        self._dispatch()

    def do_OPTIONS(self):
        self._dispatch()

    def _dispatch(self):
        self._begin()
        try:
            self._route()
        except ClientGone:
            self.close_connection = True
            self._note = "client_closed"
            if not self._status:
                self._status = 499
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
            self._note = "client_closed"
        except Exception as exc:  # never leak a traceback to the client
            log_line("%s error %s: %s" % (utc_now(), type(exc).__name__, log_safe(str(exc), 200)))
            if not self._status:
                try:
                    self._send_error_json(500, "portal_error", "internal portal error")
                except OSError:
                    self.close_connection = True
            else:
                self.close_connection = True
        finally:
            if self._has_unread_body():
                self.close_connection = True
            self._finish_log()

    def _route(self):
        try:
            path = urlsplit(self.path).path
        except ValueError:  # e.g. "//[x/..." (invalid IPv6 authority)
            path = ""
        method = self.command
        if not self.config.auth and not self._host_allowed():
            return self._send_error_json(
                403, "permission_error",
                "Host header not allowed; open the portal as http://127.0.0.1:<port>/ "
                "or start it with --allowed-host NAME")
        if method == "GET" and path == "/":
            return self._serve_index()
        if method == "GET" and path == "/health":
            return self._proxy_simple_get(self.config.gateway, "/health")
        routes = {
            ("GET", "/v1/models"): self._models,
            ("POST", "/v1/chat/completions"): self._chat,
            ("POST", "/v1/messages"): self._messages,
            ("POST", "/v1/messages/count_tokens"): self._messages,
            ("GET", "/portal/status"): self._portal_status,
            ("GET", "/portal/trace"): self._portal_trace,
            ("GET", "/portal/records"): self._portal_records,
        }
        handler = routes.get((method, path))
        if handler is None:
            return self._send_error_json(404, "not_found", "no such route: %s %s" % (method, path))
        if not self._authorized():
            return self._send_error_json(
                401, "authentication_error",
                "missing or invalid API key (Authorization: Bearer <key> or x-api-key: <key>)",
                headers=[("WWW-Authenticate", 'Bearer realm="fusion-portal"')],
            )
        if method == "POST":
            if not self.config.auth and not self._origin_allowed():
                return self._send_error_json(403, "permission_error",
                                             "cross-origin request rejected")
            content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0]
            if content_type.strip().lower() != "application/json":
                return self._send_error_json(415, "invalid_request",
                                             "Content-Type must be application/json")
        return handler()

    # Browser protection for the no-key (loopback) mode.  With keys, a page on
    # another origin cannot send the key, so these checks are not needed there
    # and would break a TLS reverse proxy that rewrites Host.

    def _host_allowed(self):
        host = self.headers.get("Host")
        if host is None:
            if self.request_version == "HTTP/1.1":
                return False
            try:
                return ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                return False
        name = host_header_name(host)
        return is_loopback_host(name) or name in self.config.allowed_hosts

    def _origin_allowed(self):
        origin = self.headers.get("Origin")
        if origin is None:  # not a browser, or a same-origin GET-like request
            return True
        host = (self.headers.get("Host") or "").strip().lower()
        try:
            parts = urlsplit(origin.strip())
        except ValueError:
            return False
        return bool(host) and parts.scheme in ("http", "https") and parts.netloc.lower() == host

    def _authorized(self):
        if not self.config.auth:
            return True
        candidates = []
        authorization = self.headers.get("Authorization", "")
        if authorization[:7].lower() == "bearer ":
            candidates.append(authorization[7:].strip())
        api_key = self.headers.get("x-api-key")
        if api_key:
            candidates.append(api_key.strip())
        for presented in candidates:
            if presented:
                name = self.config.match_key(presented)
                if name is not None:
                    self._key_name = name
                    return True
        return False

    # ---- body ------------------------------------------------------------

    def _read_body(self):
        """Return the request body, or None after sending an error response."""
        transfer = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in transfer:
            return self._read_chunked_body()
        length = self.headers.get("Content-Length")
        if length is None:
            self._body_consumed = True
            return b""
        length = length.strip()
        if not _CONTENT_LENGTH_PATTERN.fullmatch(length):
            self._send_error_json(400, "invalid_request", "invalid Content-Length")
            return None
        size = int(length)
        if size > MAX_BODY_BYTES:
            self._send_error_json(413, "request_too_large",
                                  "request body exceeds %d bytes" % MAX_BODY_BYTES)
            return None
        body = self.rfile.read(size)
        if len(body) != size:
            raise ClientGone()
        self._body_consumed = True
        return body

    def _read_chunked_body(self):
        parts = []
        total = 0
        while True:
            line = self.rfile.readline(1026)
            if not line:
                raise ClientGone()
            match = None
            if line.endswith(b"\n"):  # otherwise the size line is too long
                match = _CHUNK_SIZE_PATTERN.fullmatch(line.split(b";", 1)[0].strip())
            if match is None:
                break
            size = int(match.group(0), 16)
            if size == 0:
                for _ in range(65):  # up to 64 trailers, then a blank line
                    trailer = self.rfile.readline(8192)
                    if not trailer:
                        raise ClientGone()
                    if trailer in (b"\r\n", b"\n"):
                        self._body_consumed = True
                        return b"".join(parts)
                    if not trailer.endswith(b"\n"):
                        break
                break
            if total + size > MAX_BODY_BYTES:
                self._send_error_json(413, "request_too_large",
                                      "request body exceeds %d bytes" % MAX_BODY_BYTES)
                return None
            total += size
            chunk = self.rfile.read(size)
            if len(chunk) != size:
                raise ClientGone()
            terminator = self.rfile.read(1)
            if not terminator:
                raise ClientGone()
            if terminator == b"\r":
                terminator += self.rfile.read(1)
            if terminator not in (b"\r\n", b"\n"):
                break
            parts.append(chunk)
        self.close_connection = True
        self._send_error_json(400, "invalid_request", "invalid chunked body")
        return None

    # ---- routes ----------------------------------------------------------

    def _serve_index(self):
        try:
            with open(INDEX_PATH, "rb") as handle:
                body = handle.read()
        except OSError:
            return self._send_error_json(500, "portal_error", "index.html is missing")
        hashes = []
        for script in re.findall(rb"<script>(.*?)</script>", body, re.S):
            # Browsers hash the parsed text, where CRLF/CR became LF.
            script = script.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
            digest = hashlib.sha256(script).digest()
            hashes.append("'sha256-%s'" % _b64(digest))
        csp = (
            "default-src 'none'; script-src %s; style-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data: blob:; media-src data: blob:; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'" % (" ".join(hashes) or "'none'")
        )
        headers = [
            ("Cache-Control", "no-cache"),
            ("Content-Security-Policy", csp),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
        ]
        self._send_bytes(200, body, "text/html; charset=utf-8", headers)

    def _models(self):
        self._proxy_simple_get(self.config.gateway, "/v1/models")

    def _chat(self):
        body = self._read_body()
        if body is None:
            return
        headers = {
            "Content-Type": self.headers.get("Content-Type") or "application/json",
            "Accept": self.headers.get("Accept") or "*/*",
            "Authorization": "Bearer " + self.config.upstream_key,
        }
        self._proxy(self.config.gateway, "POST", self._upstream_target(), body, headers)

    def _messages(self):
        body = self._read_body()
        if body is None:
            return
        headers = {
            "Content-Type": self.headers.get("Content-Type") or "application/json",
            "Accept": self.headers.get("Accept") or "*/*",
            "x-api-key": self.config.upstream_key,
        }
        for name in BRIDGE_PASS_HEADERS:
            value = self.headers.get(name)
            if value is not None:
                headers[name] = value
        self._proxy(self.config.bridge, "POST", self._upstream_target(), body, headers)

    def _upstream_target(self):
        parts = urlsplit(self.path)
        return parts.path + ("?" + parts.query if parts.query else "")

    def _proxy_simple_get(self, upstream, path):
        headers = {"Accept": "application/json", "Authorization": "Bearer " + self.config.upstream_key}
        self._proxy(upstream, "GET", path, None, headers)

    # ---- proxy core ------------------------------------------------------

    def _proxy(self, upstream, method, target, body, headers):
        watch = DisconnectWatch(self.connection).start()
        conn = None
        try:
            conn = upstream.connection(CONNECT_TIMEOUT)
            try:
                conn.connect()
            except socket.timeout:
                return self._send_error_json(504, "upstream_timeout",
                                             "upstream connect timed out")
            except OSError as exc:
                return self._send_error_json(502, "upstream_unavailable",
                                             "upstream unavailable: %s" % type(exc).__name__)
            conn.sock.settimeout(READ_TIMEOUT)
            watch.attach(conn.sock)
            if body is not None:
                headers = dict(headers)
                headers["Content-Length"] = str(len(body))
            try:
                conn.request(method, upstream.prefix + target, body=body, headers=headers)
                response = conn.getresponse()
            except (ValueError, http.client.InvalidURL):
                return self._send_error_json(400, "invalid_request", "invalid upstream request")
            except socket.timeout:
                if watch.disconnected:
                    raise ClientGone()
                return self._send_error_json(504, "upstream_timeout", "upstream timed out")
            except (OSError, http.client.HTTPException) as exc:
                if watch.disconnected:
                    raise ClientGone()
                return self._send_error_json(502, "upstream_error",
                                             "upstream error: %s" % type(exc).__name__)
            content_type = response.getheader("Content-Type") or "application/json"
            relay = self._relay_headers(response)
            if content_type.split(";")[0].strip().lower() == "text/event-stream":
                self._relay_stream(response, relay, watch)
            else:
                try:
                    payload = response.read()
                except (OSError, http.client.HTTPException) as exc:
                    if watch.disconnected:
                        raise ClientGone()
                    return self._send_error_json(502, "upstream_error",
                                                 "upstream error: %s" % type(exc).__name__)
                if watch.disconnected:
                    raise ClientGone()
                watch.stop()
                self._send_bytes(response.status, payload, content_type,
                                 [h for h in relay if h[0].lower() != "content-type"])
        finally:
            watch.stop()
            if conn is not None:
                conn.close()

    @staticmethod
    def _relay_headers(response):
        out = []
        for name, value in response.getheaders():
            lower = name.lower()
            if lower in RELAY_HEADERS or lower.startswith(RELAY_HEADER_PREFIX):
                out.append((name, value))
        return out

    def _relay_stream(self, response, relay, watch):
        chunked = self.request_version != "HTTP/1.0"
        self.send_response(response.status)
        for name, value in relay:
            self.send_header(name, value)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        while True:
            try:
                data = response.read1(65536)
            except (OSError, http.client.HTTPException):
                if watch.disconnected:
                    raise ClientGone()
                self._note = "upstream_broken"
                self.close_connection = True
                break
            if watch.disconnected:
                raise ClientGone()
            if not data:
                # read1 can report EOF without raising for a short Content-Length.
                if response.length or (response.chunked and response.chunk_left):
                    self._note = "upstream_broken"
                    self.close_connection = True
                break
            try:
                if chunked:
                    self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                else:
                    self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                watch.mark_disconnected()
                raise ClientGone()
        if chunked and self._note != "upstream_broken":
            try:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                raise ClientGone()

    # ---- portal endpoints -----------------------------------------------

    def _portal_status(self):
        cfg = self.config
        with cfg.status_lock:
            cached = cfg.status_cache
            needs_refresh = not cached or time.monotonic() - cached[0] >= STATUS_CACHE_SECONDS
            if needs_refresh:
                leader = not cfg.status_refreshing
                if leader:
                    cfg.status_ready = threading.Event()
                    cfg.status_refreshing = True
                ready = cfg.status_ready
        if not needs_refresh:
            return self._send_json(200, cached[1])
        if leader:
            payload = None
            try:
                payload = self._probe_status()
            finally:
                with cfg.status_lock:
                    if payload is not None:
                        cfg.status_cache = (time.monotonic(), payload)
                    cfg.status_refreshing = False
                    ready.set()
        else:
            ready.wait()
            with cfg.status_lock:
                cached = cfg.status_cache
            if cached is None:
                return self._send_error_json(500, "portal_error", "internal portal error")
            payload = cached[1]
        return self._send_json(200, payload)

    def _probe_status(self):
        cfg = self.config
        results = {}

        def probe_gateway():
            value, error = probe_json(cfg.gateway, "/health",
                                      {"Authorization": "Bearer " + self.config.upstream_key})
            results["gateway"] = value if error is None else {"error": error}

        def probe_backend(name, upstream):
            value, error = probe_json(upstream, "/v1/models")
            if error is not None:
                results[name] = {"ok": False, "models": [], "error": error}
                return
            data = value.get("data")
            models = []
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        models.append(item["id"])
            results[name] = {"ok": True, "models": models, "error": None}

        threads = [threading.Thread(target=probe_gateway, daemon=True)]
        for name, upstream in cfg.backends:
            threads.append(threading.Thread(target=probe_backend, args=(name, upstream), daemon=True))
        deadline = time.monotonic() + PROBE_TIMEOUT * 2 + 1
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        return {
            "gateway": results.get("gateway") or {"error": "probe did not finish"},
            "backends": {
                name: results.get(name) or {"ok": False, "models": [], "error": "probe did not finish"}
                for name, _ in cfg.backends
            },
            "portal": {"version": PORTAL_VERSION, "auth": cfg.auth},
        }

    def _portal_trace(self):
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        task_id = (query.get("task_id") or [""])[0].strip()
        if not task_id or len(task_id) > 1024:
            return self._send_error_json(400, "invalid_request", "task_id is required")
        raw_limit = (query.get("limit") or ["20"])[0].strip() or "20"
        try:
            limit = int(raw_limit)
        except ValueError:
            return self._send_error_json(400, "invalid_request", "limit must be an integer")
        limit = max(1, min(100, limit))
        try:
            rows = read_trace_rows(self.config.trace_path, task_id, limit)
        except OSError:
            return self._send_json(200, {"rows": [], "error": "trace file is not readable"})
        self._send_json(200, {"rows": rows})

    def _portal_records(self):
        if not self.config.records_path:
            return self._send_error_json(404, "not_found", "records disabled")
        # Re-read on every request so a refreshed file shows without a restart.
        # Error messages never include the path.
        try:
            records = read_records(self.config.records_path)
        except FileNotFoundError:
            return self._send_error_json(404, "not_found", "records file not found")
        except OSError:
            return self._send_error_json(500, "portal_error", "records file is not readable")
        except (ValueError, RecursionError):
            return self._send_error_json(500, "portal_error", "records file is not valid JSON")
        self._send_json(200, records)


def _reject_constant(name):
    raise ValueError("non-finite number %s" % name)


def _finite_float(text):
    # A literal such as 1e999 overflows to inf without going through
    # parse_constant; json.dumps would then write the bare token Infinity.
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number %s" % text)
    return value


def read_records(path):
    """Return the records JSON object.  FileNotFoundError when missing (also
    when a parent is not a directory), OSError when unreadable, ValueError when
    too large, not UTF-8, not strict JSON (NaN/Infinity, or a number that
    overflows to infinity such as 1e999) or not an object."""
    try:
        handle = open(path, "rb")
    except NotADirectoryError:
        raise FileNotFoundError(path)
    with handle:
        data = handle.read(MAX_RECORDS_BYTES + 1)
    if len(data) > MAX_RECORDS_BYTES:
        raise ValueError("records file too large")
    try:
        value = json.loads(data.decode("utf-8-sig"), parse_constant=_reject_constant,
                           parse_float=_finite_float)
    except UnicodeDecodeError:
        raise ValueError("records file is not UTF-8")
    if not isinstance(value, dict):
        raise ValueError("records JSON is not an object")
    return value


def _b64(data):
    import base64
    return base64.b64encode(data).decode("ascii")


def probe_json(upstream, path, headers=None):
    """GET a small JSON object; returns (value, None) or (None, error string)."""
    conn = upstream.connection(PROBE_TIMEOUT)
    request_headers = {"Accept": "application/json"}
    request_headers.update(headers or {})
    try:
        conn.request("GET", upstream.prefix + path, headers=request_headers)
        response = conn.getresponse()
        raw = response.read(4 * 1024 * 1024)
        if response.status != 200:
            return None, "HTTP %d" % response.status
        try:
            value = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None, "invalid JSON"
        if not isinstance(value, dict):
            return None, "unexpected JSON"
        return value, None
    except socket.timeout:
        return None, "timeout"
    except (OSError, http.client.HTTPException) as exc:
        return None, type(exc).__name__
    finally:
        conn.close()


class PortalServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64
    allow_reuse_address = True


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fusion-MOA v0.9.4.8 portal: demo page + authenticated single entry")
    parser.add_argument("--host", default=os.environ.get("FUSION_PORTAL_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=os.environ.get("FUSION_PORTAL_PORT", "19080"))
    parser.add_argument("--gateway", default=DEFAULT_GATEWAY)
    parser.add_argument("--bridge", default=DEFAULT_BRIDGE)
    parser.add_argument("--trace", default=DEFAULT_TRACE)
    parser.add_argument("--records", default=None,
                        help="completed-results JSON served at /portal/records, re-read per request "
                             "(disabled by default)")
    parser.add_argument("--api-keys", default=None,
                        help="file with one key per line (optional name:key); # comments")
    parser.add_argument("--backends", default=os.environ.get("FUSION_PORTAL_BACKENDS", DEFAULT_BACKENDS))
    parser.add_argument("--allowed-host", action="append", default=[], metavar="NAME",
                        help="extra Host name accepted in no-key mode (repeatable); "
                             "loopback names are always accepted")
    args = parser.parse_args(argv)

    if not is_loopback_host(args.host) and not args.api_keys:
        sys.stderr.write(
            "error: --host %s is not a loopback address; refusing to start without "
            "--api-keys (the Gateway and Claude bridge have no authentication of their "
            "own). Use --host 127.0.0.1 with an SSH tunnel, or pass --api-keys FILE.\n"
            % args.host)
        return 2
    try:
        config = PortalConfig(args)
    except (OSError, ValueError) as exc:
        sys.stderr.write("error: %s\n" % exc)
        return 2
    if not os.path.isfile(INDEX_PATH):
        sys.stderr.write("warning: %s not found; GET / will fail\n" % INDEX_PATH)

    PortalHandler.config = config
    server_class = PortalServer
    if ":" in args.host.strip("[]"):
        server_class = type("PortalServer6", (PortalServer,), {"address_family": socket.AF_INET6})
    try:
        server = server_class((args.host.strip("[]"), args.port), PortalHandler)
    except OSError as exc:
        sys.stderr.write("error: cannot listen on %s:%d: %s\n" % (args.host, args.port, exc))
        return 2
    log_line("%s fusion-portal %s listening on http://%s:%d auth=%s keys=%d gateway=%s "
             "bridge=%s backends=%s records=%s" % (
                 utc_now(), PORTAL_VERSION, args.host, args.port,
                 "on" if config.auth else "off", len(config.keys or []),
                 config.gateway.url, config.bridge.url,
                 ",".join(name for name, _ in config.backends),
                 "on" if config.records_path else "off"))
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
