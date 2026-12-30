"""End-to-end local sockets and worker admission faults."""
import io
import json
import sys
import threading
import time
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..config import Config
from ..server import Handler, Sidecar


class TransportFaults(unittest.TestCase):
    def start(self, service):
        threading.Thread(target=service.serve_forever, args=(.01,), daemon=True).start()
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)
        return service.server_port

    def test_start_failure_releases_slot(self):
        with Sidecar(Config(max_concurrent=1), port=0) as service:
            handler = object.__new__(Handler)
            handler.server = service
            handler.path = "/v1/messages"
            handler.headers = {}
            handler.wfile = io.BytesIO()
            handler.request_version = "HTTP/1.1"
            handler.requestline = "POST /v1/messages HTTP/1.1"
            with patch.object(threading.Thread, "start", side_effect=RuntimeError):
                handler.do_POST()
            self.assertEqual(service.stats["active"], 0)
            self.assertTrue(service.slots.acquire(False))
            self.assertIn(b" 400 ", handler.wfile.getvalue())

    def test_disconnected_caller_cancels_model(self):
        entered, cancelled = threading.Event(), threading.Event()

        class HangingModel(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.connection.settimeout(3)
                entered.set()
                if not self.connection.recv(1):
                    cancelled.set()

        peer = self.start(ThreadingHTTPServer(("127.0.0.1", 0), HangingModel))
        cfg = Config(upstream_base_url=f"http://127.0.0.1:{peer}/v1", universal_mode=True, max_concurrent=1)
        service = Sidecar(cfg, port=0)
        conn = HTTPConnection("127.0.0.1", self.start(service), timeout=3)
        conn.request("POST", "/v1/messages", json.dumps(dict(
            model="test", messages=[dict(role="user", content="q")], stream=True)))
        try:
            self.assertTrue(entered.wait(2))
        finally:
            conn.close()
        self.assertTrue(cancelled.wait(1))
        self.assertTrue(service.slots.acquire(timeout=1))

    def test_late_failures_and_serialization_precede_commit(self):
        for endpoint in ("/v1/messages", "/v1/chat/completions"):
            for stream in (True, False):
                with self.subTest(path=endpoint, stream=stream):
                    def fail(*args, **kwargs):
                        time.sleep(.03)
                        return {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]}
                    cfg = Config(universal_mode=True, keepalive_seconds=.005)
                    port = self.start(Sidecar(cfg, fail, port=0))
                    conn = HTTPConnection("127.0.0.1", port, timeout=2)
                    conn.request("POST", endpoint, json.dumps(dict(
                        model="test", messages=[dict(role="user", content="q")], stream=stream)))
                    with conn.getresponse() as response:
                        raw = response.read()
                        self.assertEqual(response.status, 400)
                        self.assertEqual(int(response.headers["Content-Length"]), len(raw))
                        self.assertIn("error", json.loads(raw))
                    conn.close()
