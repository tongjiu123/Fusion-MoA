"""Loopback-only regressions for cancellation, resource release and telemetry."""
from contextlib import redirect_stderr
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import resource
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import server
from ..config import Config, Over1MRescueError
from ..tier2_moa_rlm import parallel_map


def rss():
    return server._rss_mib() or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1 << 20 if sys.platform == "darwin" else 1024)


class TransportRegression(unittest.TestCase):
    def start(self, service):
        threading.Thread(target=service.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)
        return service.server_port

    def post(self, port, body):
        conn = HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("POST", "/v1/chat/completions", body)
            with conn.getresponse() as response:
                data = response.read()
                self.assertNotIn(b"private_marker", data)
                self.assertEqual(response.getheader("Connection"), "close")
                return response.status
        finally:
            conn.close()

    def test_first_rejection_interrupts_blocked_first_task_and_skips_pending(self):
        entered, closed = threading.Event(), threading.Event()
        calls = []

        class Peer(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if data["model"] == "hang":
                    self.connection.settimeout(4)
                    entered.set()
                    if not self.connection.recv(1):
                        closed.set()
                else:
                    entered.wait(3)
                    self.wfile.write(b"HTTP/1.0 400 Bad Request\r\nContent-Length: 2\r\n\r\n{}")

        port = self.start(ThreadingHTTPServer(("127.0.0.1", 0), Peer))

        def call(job):
            calls.append(job)
            return server.upstream(f"http://127.0.0.1:{port}", 5, [], model=job)

        start = time.monotonic()
        with self.assertRaisesRegex(Over1MRescueError, "Upstream rejected"):
            parallel_map(call, ["hang", "reject"] + ["pending"] * 20, 2, start + 5)
        self.assertTrue(closed.wait(.5))
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertCountEqual(calls, ["hang", "reject"])

    def test_response_closed_on_200_and_failed_reads(self):
        with patch.object(server.http.client, "HTTPConnection") as client:
            for status in (200, 400):
                response = Mock(status=status, read=Mock(side_effect=ConnectionResetError))
                client.return_value.getresponse.return_value = response
                with self.assertRaises((ConnectionResetError, Over1MRescueError)):
                    server.upstream("http://127.0.0.1", 2, [])
                response.close.assert_called_once_with()
            self.assertEqual(client.return_value.close.call_count, 2)

    def test_repeated_large_rejections_drain_sockets_release_memory_and_redact(self):
        class Reject(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.wfile.write(b"HTTP/1.0 400 Bad Request\r\nContent-Length: 14\r\n\r\nprivate_marker")

        peer = self.start(ThreadingHTTPServer(("127.0.0.1", 0), Reject))
        cfg = Config(upstream_base_url=f"http://127.0.0.1:{peer}", max_concurrent=1)
        service = server.Sidecar(cfg, port=0)
        port = self.start(service)
        payload = json.dumps(dict(model="private_marker", stream=True, messages=[
            dict(role="user", content="private_marker" + "\x00" * 700000)])).encode()
        fd_dir = "/proc/self/fd" if sys.platform == "linux" else "/dev/fd"
        log = io.StringIO()
        with redirect_stderr(log), patch.object(server, "_reclaim", wraps=server._reclaim) as reclaim:
            # Warm the per-thread allocator caches before measuring steady state.
            for _ in range(10):
                self.assertEqual(self.post(port, payload), 400)
            baseline, fd_count = rss(), len(os.listdir(fd_dir))
            for _ in range(16):
                self.assertEqual(self.post(port, payload), 400)
            self.assertTrue(service.slots.acquire(False))
            try:
                self.assertEqual(self.post(port, b"{}"), 429)
            finally:
                service.slots.release()
            until = time.monotonic() + 1
            while len(log.getvalue().splitlines()) < 27 and time.monotonic() < until:
                time.sleep(.01)
            self.assertEqual(reclaim.call_count, 26)
        self.assertLessEqual(len(os.listdir(fd_dir)), fd_count + 1)
        self.assertLess(rss() - baseline, 48)
        if sys.platform == "linux":
            rows = Path("/proc/net/tcp").read_text().splitlines()[1:]
            self.assertEqual(sum(row.split()[2].endswith(f":{peer:04X}") and
                                 row.split()[3] == "08" for row in rows), 0)
        self.assertNotIn("private_marker", log.getvalue())
        records = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(len(records), 27)
        self.assertEqual(records[-1]["outcome"], "busy")
        self.assertEqual(records[-1]["status"], 429)
        for row in records[:-1]:
            self.assertEqual(set(row), {"ts_utc", "protocol", "strategy", "req_bytes",
                                         "orig_tokens_est", "shards", "calls", "status",
                                         "outcome", "error_code", "wall_s", "active", "rss_mib"})
            self.assertEqual(row["status"], 400)
            self.assertEqual(row["error_code"], "upstream_rejected")
            self.assertEqual(row["calls"], 1)
            self.assertEqual(row["req_bytes"], len(payload))
            self.assertEqual(row["active"], 0)
