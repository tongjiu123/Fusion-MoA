"""Opt-in benchmark transport. Direct connections only, no redirects, retries or body logging."""
import http.client
import json
import socket
import threading
import time

from .protocol import dumps


def _active(host):
    conn = http.client.HTTPConnection(host, 18099, timeout=5)
    try:
        conn.request("GET", "/api/live")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("Dashboard unavailable")
        snapshot = json.loads(response.read(8 << 20))
        summary = snapshot.get("summary", snapshot)
        n = summary["total_active"]
        if (snapshot.get("ok") is not True or type(n) is not int or n < 0
                or type(summary.get("total_queued")) is not int or summary["total_queued"] != 0
                or not snapshot.get("server_now")):
            raise ValueError("Unknown or queued traffic")
        return n, snapshot["server_now"]
    finally:
        conn.close()


class _Guard:
    def __init__(self, host, key):
        self.host, self.key = host, key
        self.failure = ""
        self.snapshot = None
        self.last_fresh = time.monotonic()
        self.deadline = float("inf")
        self.lock = threading.Lock()
        self.admission = threading.Lock()
        self.stop = threading.Event()
        self.sockets: dict[socket.socket, float] = {}

    def abort(self, reason=""):
        if not self.failure:
            self.failure = reason
        self.stop.set()
        with self.lock:
            for sock in self.sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def check(self, *, admission=True):
        if self.stop.is_set():
            raise ValueError("Benchmark stopped")
        # Attribute a snapshot to the sockets open when polling began. A
        # response may finish while the dashboard is serializing the snapshot.
        with self.lock:
            active = len(self.sockets)
        # /api/live caches snapshots for four seconds. Never count one
        # observation twice or admit work against a stale excess count.
        while True:
            sample = _active(self.host)
            n, stamp = sample if isinstance(sample, tuple) else (sample, None)
            if stamp is None or stamp != self.snapshot:
                self.snapshot = stamp
                self.last_fresh = time.monotonic()
                if n > active:
                    self.abort("excess activity")
                    raise ValueError("Traffic")
                break
            if time.monotonic() - self.last_fresh > 10:
                raise TimeoutError("Stale dashboard")
            if not admission or n <= active:
                break
            if self.stop.wait(0.25):
                raise ValueError("Stopped")
        with self.lock:
            if any(time.monotonic() >= t for t in self.sockets.values()):
                raise TimeoutError("Deadline")

    def watch(self):
        while not self.stop.wait(0.5):
            try:
                with self.admission:
                    self.check(admission=False)
            except Exception as exc:
                self.abort("monitor or deadline (" + type(exc).__name__ + ")")

    def __call__(self, messages, **options):
        deadline = min(self.deadline, time.monotonic() + 300)
        conn = http.client.HTTPConnection(self.host, 18043, timeout=300)
        sock = None
        try:
            payload = dumps(dict(options, messages=messages, stream=False)).encode()
            with self.admission:
                self.check()
                conn.timeout = deadline - time.monotonic()
                if conn.timeout <= 0:
                    raise TimeoutError("Deadline")
                conn.connect()
                sock = conn.sock
                with self.lock:
                    if self.stop.is_set() or len(self.sockets) >= 4 or sock is None:
                        raise ValueError("Admission denied")
                    self.sockets[sock] = deadline
            if self.stop.is_set():
                raise ValueError("Benchmark stopped")
            conn.request("POST", "/v1/chat/completions", payload, {
                "Content-Type": "application/json", "Authorization": "Bearer " + self.key})
            response = conn.getresponse()
            if response.status != 200:
                self.abort(f"router HTTP {response.status}")
                raise ValueError("Router rejected benchmark")
            return json.loads(response.read(16 << 20))
        except Exception:
            self.abort("transport failure")
            raise
        finally:
            with self.lock:
                if sock is not None:
                    self.sockets.pop(sock, None)
            conn.close()


def guarded_suite(run_suite, host, key):
    """Only return aggregate rows or a fixed reason. Never print exception details."""
    if not host:
        return "skipped: missing host", []
    guard = _Guard(host, key)
    try:
        sample = _active(host)
        if (sample[0] if isinstance(sample, tuple) else sample) != 0:
            return "skipped: cluster busy", []
    except Exception:
        return "skipped: idle status unverified", []
    if not key:
        return "skipped: missing credential", []
    watcher = threading.Thread(target=guard.watch, daemon=True)
    watcher.start()
    try:
        rows = run_suite(guard)
        with guard.admission:
            guard.check()
        return "completed", rows
    except Exception:
        return "aborted: " + (guard.failure or "evaluation or dashboard failure"), []
    finally:
        guard.abort()
        watcher.join(timeout=3)
