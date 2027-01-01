"""Qualification transport checks; no Docker, model services, or remote calls."""

import base64
import io
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from qualification.stdio_relay import DockerRelay, _request_headers, _target


def event(path="/v1/messages", body=None):
    return {"kind": "request", "id": "test-request", "method": "POST", "path": path,
            "headers": {"Authorization": "Bearer do-not-save", "x-api-key": "secret",
                        "Content-Type": "application/json", "anthropic-version": "2023-06-01"},
            "body": base64.b64encode(json.dumps(body or {"messages": [{"role": "user",
                      "content": "current task"}], "stream": True}).encode()).decode()}


class Response:
    status = 200

    def __init__(self):
        self.chunks = iter([b"event: content_block_delta\ndata: {\"text\":\"ok\"}\n\n",
                            b"event: message_stop\ndata: {}\n\n", b""])

    def getheaders(self):
        return [("Content-Type", "text/event-stream"), ("Transfer-Encoding", "chunked"),
                ("Content-Length", "999"), ("request-id", "upstream-request")]

    def read1(self, _):
        return next(self.chunks)


class Connection:
    def __init__(self, *args, **kwargs):
        self.sock = None
        self.request_args = None
        self.closed = False

    def request(self, *args, **kwargs):
        self.request_args = (args, kwargs)

    def getresponse(self):
        return Response()

    def close(self):
        self.closed = True


class RelayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.relay = DockerRelay("owned-container", "/tmp/stdio_relay.py",
                                 "http://127.0.0.1:19121", self.temporary.name)
        self.sent = []
        self.relay._send = self.sent.append

    def test_target_is_loopback_and_never_has_credentials(self):
        self.assertEqual(_target("http://localhost:19121").port, 19121)
        for url in ("https://example.com", "http://192.0.2.1", "http://127.0.0.1@external",
                    "http://secret@127.0.0.1", "http://localhost?token=secret"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                _target(url)

    def test_headers_remove_all_incoming_credentials(self):
        headers = _request_headers(event()["headers"])
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("x-api-key", headers)
        self.assertEqual(headers["anthropic-version"], "2023-06-01")

    def test_explicit_task_and_attempt_identity_passes_unchanged(self):
        scoped = {"X-Fusion-Task-Id": "opaque-task", "X-Fusion-Run-Id": "opaque-run",
                  "X-Fusion-Trial-Id": "opaque-trial", "X-Fusion-Attempt-Id": "opaque-attempt"}
        self.assertEqual(_request_headers(scoped), scoped)

    def test_forward_stream_preserves_bytes_and_saves_only_body(self):
        connection = Connection()
        request = event()
        with patch("qualification.stdio_relay.http.client.HTTPConnection", return_value=connection):
            self.relay._forward(request)
        self.assertEqual([row["kind"] for row in self.sent], ["start", "chunk", "chunk", "end"])
        self.assertEqual(self.sent[0]["headers"], {"Content-Type": "text/event-stream",
                                                  "request-id": "upstream-request"})
        self.assertIn(b"content_block_delta", base64.b64decode(self.sent[1]["body"]))
        args, kwargs = connection.request_args
        self.assertEqual(args, ("POST", "/v1/messages"))
        self.assertEqual(kwargs["body"], base64.b64decode(request["body"]))
        self.assertEqual(kwargs["headers"]["Authorization"],
                         "Bearer qualification-only-not-a-real-key")
        self.assertTrue(connection.closed)
        self.assertEqual(len(self.relay.requests), 1)
        saved = self.relay.requests[0]
        self.assertEqual(saved.read_bytes(), kwargs["body"])
        self.assertEqual(saved.stat().st_mode & 0o777, 0o600)
        self.assertNotIn("do-not-save", saved.read_text())
        self.assertEqual(self.relay.errors, [])

    def test_non_message_endpoint_has_no_content_evidence(self):
        with patch("qualification.stdio_relay.http.client.HTTPConnection", return_value=Connection()):
            self.relay._forward(event("/telemetry"))
        self.assertEqual(self.relay.requests, [])
        self.assertEqual(list(Path(self.temporary.name).iterdir()), [])

    def test_absolute_path_does_not_escape_target(self):
        with patch("qualification.stdio_relay.http.client.HTTPConnection") as connection:
            self.relay._forward(event("http://elsewhere/private"))
        connection.assert_not_called()
        self.assertEqual(self.sent[0]["status"], 502)
        self.assertEqual(self.relay.requests, [])

    def test_transport_timeout_is_not_fabricated_model_completion(self):
        connection = Connection()
        connection.getresponse = lambda: (_ for _ in ()).throw(TimeoutError("contains secret"))
        with patch("qualification.stdio_relay.http.client.HTTPConnection", return_value=connection):
            self.relay._forward(event())
        self.assertEqual(self.sent[0]["status"], 502)
        self.assertEqual(self.relay.errors, ["TimeoutError"])
        self.assertNotIn("contains secret", json.dumps(self.sent))
        self.assertTrue(connection.closed)

    def test_close_only_terminates_owned_process_group_when_needed(self):
        self.relay.process = type("FakeProcess", (), {
            "stdin": io.StringIO(), "stdout": io.StringIO(), "pid": 12345,
            "wait": lambda self, timeout: 0})()
        with patch("qualification.stdio_relay.os.killpg") as kill:
            self.relay.close()
            self.relay.close()
        kill.assert_not_called()
        self.assertTrue(self.relay.process.stdin.closed)


class LoopbackTransportTests(unittest.TestCase):
    def test_real_child_process_streams_http_without_docker_or_network_access(self):
        """Loopback only; Docker execution itself is separately qualified."""
        received = []
        response_body = b'event: message_start\ndata: {}\n\nevent: message_stop\ndata: {}\n\n'

        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                received.append((dict(self.headers), self.rfile.read(
                    int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(response_body)
                self.wfile.flush()

        upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        upstream.daemon_threads = True
        serving = threading.Thread(target=upstream.serve_forever, daemon=True)
        serving.start()
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        original_popen = subprocess.Popen
        script = Path(__file__).resolve().parents[1] / "qualification" / "stdio_relay.py"

        def local_child(command, **kwargs):
            self.assertEqual(command[:4], ["docker", "exec", "-i", "owned-container"])
            return original_popen([sys.executable, str(script), *command[6:]], **kwargs)

        try:
            with tempfile.TemporaryDirectory() as evidence:
                relay = DockerRelay("owned-container", str(script),
                                    f"http://127.0.0.1:{upstream.server_port}", evidence,
                                    port=port, request_timeout=5)
                with patch("qualification.stdio_relay.subprocess.Popen", side_effect=local_child):
                    with relay:
                        client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        client.request("POST", "/v1/messages", body=b'{"stream":true}', headers={
                            "Content-Type": "application/json", "Authorization": "Bearer secret",
                            "X-Fusion-Task-Id": "opaque-task"})
                        response = client.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.read(), response_body)
                        client.close()
                        self.assertEqual(relay.requests[0].read_text(), '{"stream":true}')
                    self.assertEqual(relay.process.returncode, 0)
                self.assertEqual(received[0][0]["X-Fusion-Task-Id"], "opaque-task")
                self.assertNotIn("secret", json.dumps(received[0][0]))
                self.assertEqual(relay.errors, [])
        finally:
            upstream.shutdown()
            upstream.server_close()
            serving.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
