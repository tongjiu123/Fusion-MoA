"""CPU-only qualification transport for network-isolated Docker tools.

This is not a production proxy or a checkpoint mechanism. The child listens only
inside its container; docker exec stdio carries HTTP to a host loopback bridge.
Only request bodies for /v1/messages are saved (private qualification evidence).
"""

import argparse
import base64
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid


_HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length",
                "proxy-authorization", "proxy-authenticate", "te", "trailer", "upgrade"}
_REQUEST_HEADERS = {"content-type", "accept", "anthropic-version", "anthropic-beta",
                    "user-agent", "x-stainless-lang", "x-stainless-package-version",
                    "x-fusion-task-id", "x-fusion-run-id", "x-fusion-trial-id",
                    "x-fusion-attempt-id"}
_DUMMY_AUTH = "Bearer qualification-only-not-a-real-key"


def _target(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("qualification relay target must be an HTTP loopback URL")
    return parsed


def _request_headers(headers):
    # Never forward or persist credentials from the real CLI configuration.
    return {key: value for key, value in headers.items() if key.lower() in _REQUEST_HEADERS}


def _response_headers(headers):
    return {key: value for key, value in headers.items() if key.lower() not in _HOP_HEADERS}


class DockerRelay:
    """Context-managed transport; caller owns container creation/removal.

    Copy this file to ``script_path`` in the container before starting. A second
    model request can remain pending until the caller captures its boundary and
    closes the relay. No model call, Docker configuration, mount or firewall is
    changed by this class.
    """

    def __init__(self, container, script_path, target_base_url, evidence_dir, *,
                 port=19127, request_timeout=120, docker_binary="docker"):
        self.target = _target(target_base_url)
        self.container = container
        self.script_path = script_path
        self.evidence_dir = Path(evidence_dir)
        self.port = int(port)
        self.request_timeout = float(request_timeout)
        if not 0 < self.port < 65536 or self.request_timeout <= 0:
            raise ValueError("invalid relay port or deadline")
        self.docker_binary = docker_binary
        self.requests = []
        self.errors = []
        self.process = None
        self._reader = None
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._connections = set()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def start(self):
        if self.process is not None:
            raise RuntimeError("relay already started")
        self.evidence_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.process = subprocess.Popen(
            [self.docker_binary, "exec", "-i", self.container, "/opt/fusion-harness-python/launch-python", self.script_path,
             "--child", "--port", str(self.port), "--timeout", str(self.request_timeout)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", bufsize=1, start_new_session=True,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        if not self._ready.wait(10):
            self.close()
            raise RuntimeError("container qualification relay did not become ready")
        return self

    def _send(self, event):
        with self._write_lock:
            if self._closed.is_set() or not self.process or self.process.stdin.closed:
                return
            try:
                self.process.stdin.write(json.dumps(event, separators=(",", ":")) + "\n")
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                self.errors.append("relay_stdin_closed")

    def _read(self):
        try:
            for line in self.process.stdout:
                event = json.loads(line)
                if event.get("kind") == "ready":
                    self._ready.set()
                elif event.get("kind") == "request":
                    threading.Thread(target=self._forward, args=(event,), daemon=True).start()
        except (ValueError, OSError):
            self.errors.append("relay_stdout_invalid_or_closed")

    def _record(self, event, body):
        if urlsplit(event["path"]).path != "/v1/messages":
            return
        # The raw body is intentionally private: it contains actual tool history.
        # No header, token or error string is included in evidence filenames/data.
        with self._state_lock:
            path = self.evidence_dir / f"anthropic-request-{len(self.requests) + 1:04d}.json"
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as output:
                output.write(body)
            self.requests.append(path)

    def _forward(self, event):
        request_id = event["id"]
        connection = None
        started = False
        try:
            path = event["path"]
            parsed = urlsplit(path)
            if parsed.scheme or parsed.netloc or not path.startswith("/"):
                raise ValueError("non-relative request target")
            body = base64.b64decode(event["body"], validate=True)
            self._record(event, body)
            headers = _request_headers(event.get("headers", {}))
            headers["Authorization"] = _DUMMY_AUTH
            connection = http.client.HTTPConnection(
                self.target.hostname, self.target.port or 80, timeout=self.request_timeout)
            with self._state_lock:
                self._connections.add(connection)
            deadline = time.monotonic() + self.request_timeout
            connection.request(event["method"], self.target.path.rstrip("/") + path,
                               body=body, headers=headers)
            response = connection.getresponse()
            self._send({"id": request_id, "kind": "start", "status": response.status,
                        "headers": _response_headers(dict(response.getheaders()))})
            started = True
            while not self._closed.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("relay deadline")
                if connection.sock is not None:
                    connection.sock.settimeout(remaining)
                chunk = response.read1(65536)
                if not chunk:
                    break
                self._send({"id": request_id, "kind": "chunk",
                            "body": base64.b64encode(chunk).decode("ascii")})
            self._send({"id": request_id, "kind": "end"})
        except (OSError, ValueError, http.client.HTTPException) as exc:
            self.errors.append(type(exc).__name__)
            if not started:
                self._send({"id": request_id, "kind": "start", "status": 502,
                            "headers": {"Content-Type": "application/json"}})
                self._send({"id": request_id, "kind": "chunk", "body": base64.b64encode(
                    b'{"error":"qualification_transport_failed"}').decode("ascii")})
            self._send({"id": request_id, "kind": "end"})
        finally:
            if connection is not None:
                connection.close()
                with self._state_lock:
                    self._connections.discard(connection)

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        with self._state_lock:
            for connection in tuple(self._connections):
                connection.close()
        if self.process is not None:
            # stdin EOF makes the container child shut down its own HTTP listener.
            with self._write_lock:
                if not self.process.stdin.closed:
                    self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Only the docker-exec process group started by this instance.
                os.killpg(self.process.pid, signal.SIGTERM)
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=3)
            if self._reader:
                self._reader.join(timeout=1)
            self.process.stdout.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


def _child(port, timeout):
    pending = {}
    pending_lock = threading.Lock()
    output_lock = threading.Lock()

    def emit(event):
        with output_lock:
            sys.stdout.write(json.dumps(event, separators=(",", ":")) + "\n")
            sys.stdout.flush()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_GET(self):
            self._handle()

        def do_POST(self):
            self._handle()

        def _handle(self):
            request_id = uuid.uuid4().hex
            inbox = queue.Queue()
            started = False
            self.close_connection = True
            with pending_lock:
                pending[request_id] = inbox
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                emit({"kind": "request", "id": request_id, "method": self.command,
                      "path": self.path, "headers": _request_headers(dict(self.headers)),
                      "body": base64.b64encode(body).decode("ascii")})
                deadline = time.monotonic() + timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    event = inbox.get(timeout=remaining)
                    if event["kind"] == "start":
                        self.send_response(event["status"])
                        for key, value in _response_headers(event.get("headers", {})).items():
                            self.send_header(key, value)
                        self.send_header("Connection", "close")
                        self.end_headers()
                        started = True
                    elif event["kind"] == "chunk":
                        self.wfile.write(base64.b64decode(event["body"], validate=True))
                        self.wfile.flush()
                    elif event["kind"] == "end":
                        break
            except queue.Empty:
                if not started:
                    self.send_error(504, "Qualification relay deadline")
            except (OSError, ValueError):
                pass
            finally:
                with pending_lock:
                    pending.pop(request_id, None)

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True

    def read_responses():
        try:
            for line in sys.stdin:
                event = json.loads(line)
                with pending_lock:
                    inbox = pending.get(event.get("id"))
                if inbox is not None:
                    inbox.put(event)
        finally:
            server.shutdown()

    threading.Thread(target=read_responses, daemon=True).start()
    emit({"kind": "ready", "port": server.server_port})
    try:
        server.serve_forever(poll_interval=0.05)
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", action="store_true", required=True)
    parser.add_argument("--port", type=int, default=19127)
    parser.add_argument("--timeout", type=float, default=120)
    arguments = parser.parse_args()
    _child(arguments.port, arguments.timeout)
