"""Offline regressions for pre-upload admission and first-occurrence overflow."""
from concurrent.futures import ThreadPoolExecutor
import errno
import io
import json
import socket
import threading
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as br
import test_bridge_hardening as bridge
import test_over1m_canary as canary


class ReloadTests(unittest.TestCase):
    def test_handoff_serves_clients_already_in_accept_queue(self):
        class Reply(br.socketserver.BaseRequestHandler):
            def handle(self):
                self.request.sendall(self.request.recv(16))

        with br.Server(("127.0.0.1", 0), Reply) as server:
            server.daemon_threads = False
            clients = []
            for i in range(3):
                sock = socket.create_connection(server.server_address, timeout=2)
                self.addCleanup(sock.close)
                sock.sendall(bytes([i]))
                clients.append(sock)
            # Model the instant serve_forever exits without accepting the
            # pending sockets. A bare listener.close() resets these clients.
            server.close_listener()
            self.assertEqual(server.fileno(), -1)
            for i, sock in enumerate(clients):
                self.assertEqual(sock.recv(16), bytes([i]))


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.gate = canary.RescueGateTests()
        self.gate.setUp()
        self.addCleanup(self.gate.doCleanups)
        self.gate.raw = b"x" * (4 << 20)
        logging = patch.object(br, "log")
        self.log = logging.start()
        self.addCleanup(logging.stop)

    def test_fifth_rescue_never_opens_socket_or_uploads(self):
        waiting, release = threading.Barrier(5), threading.Event()
        self.gate.r.status = 400

        def hold():
            waiting.wait(timeout=5)
            release.wait(timeout=5)
            return self.gate.conn.getresponse.return_value

        self.gate.conn.getresponse.side_effect = hold
        with ThreadPoolExecutor(max_workers=4) as pool, \
                patch("builtins.open", lambda *args: io.BytesIO(b"auto")):
            futures = [pool.submit(self.gate.h._rescue_overflow, self.gate.path, self.gate.raw,
                                   "test", False, self.gate.count) for _ in range(4)]
            try:
                waiting.wait(timeout=5)
                br.Handler.reject_over1m(*self.gate.status, self.gate.reject, raw=self.gate.raw)
                self.gate.h.error.assert_called_once_with(400, "invalid_request_error", "too long", False)
                self.assertEqual(self.gate.client.call_count, 4)
                self.assertEqual(self.gate.conn.request.call_count, 4)
                self.log.assert_called_once()
                result = self.log.call_args.kwargs
                self.assertEqual(result["outcome"], "busy")
                self.assertFalse(result["committed"])
                self.assertIsNone(result["sidecar_status"])
                self.assertLess(result["total_seconds"], 0.5)
            finally:
                release.set()
            self.assertFalse(any(f.result() for f in futures))
        self.gate.conn.getresponse.side_effect = None
        self.gate.r.status = 200
        self.assertTrue(self.gate.attempt())

    def test_socket_errors_log_errno_only_and_release_slot(self):
        for number in (errno.ECONNREFUSED, errno.EPIPE, errno.ECONNRESET, errno.ETIMEDOUT):
            self.gate.conn.request.side_effect = OSError(number, "private input")
            self.assertFalse(self.gate.attempt())
            result = self.log.call_args.kwargs
            self.assertEqual(result["errno"], errno.errorcode[number])
            self.assertNotIn("private", json.dumps(result))
        self.gate.conn.request.side_effect = None
        self.assertTrue(self.gate.attempt())


class FirstOverflowTests(unittest.TestCase):
    def setUp(self):
        self.fixture = bridge.BridgeHardeningTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.request["messages"][0]["content"] = "密" * 1_439_992
        self.fixture.request["stream"] = False

    def post(self, *, prompt=1_158_778, stream=False, mode=b"auto", internal=False,
             mismatch=False, anthropic=False, direct=False):
        self.fixture.request["stream"] = stream
        msg = (f"This model's maximum context length is 1048576 tokens. However, you requested "
               f"128 output tokens and your prompt contains at least {prompt} input tokens, "
               f"for a total of at least {prompt + 128} tokens. Please reduce the length of the "
               f"input prompt or the number of requested output tokens. "
               f"(parameter=input_tokens, value={prompt + int(mismatch)}) "
               f"The prompt alone is {prompt - 1048576} tokens over the window, "
               "so no output budget can make it fit.")
        if direct:
            msg = (f"This model's maximum context length is 1048576 tokens. However, your prompt "
                   f"contains {prompt} input tokens, which exceeds this limit even without any output "
                   f"tokens. Please reduce the length of the input prompt. "
                   f"(parameter=input_tokens, value={prompt + int(mismatch)})")
        error = json.dumps({"error": {"code": 400, "message": msg}}).encode()
        backend = io.BytesIO(b"data: " + error + b"\n\n" if stream else error)
        backend.status = 200 if stream else 400
        kind = "text/event-stream" if stream else "application/json"
        backend.getheader = {"Content-Type": kind}.get
        connection = Mock()
        connection.getresponse.return_value = backend
        with patch.object(br, "connect", return_value=(connection, "/model")), \
                patch("builtins.open", lambda *args: io.BytesIO(mode)), \
                patch.object(br.http.client, "HTTPConnection") as client:
            sidecar = client.return_value.getresponse.return_value.__enter__.return_value
            sidecar.status = 200
            sidecar.getheader.return_value = kind
            sidecar.read.return_value = b'{"content":[{"type":"text","text":"ok"}]}'
            sidecar.read1.side_effect = [b'event: message_start\ndata: {"type":"message_start"}\n\n',
                                         b'event: message_stop\ndata: {"type":"message_stop"}\n\n', b""]
            if not anthropic:
                sidecar.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
                sidecar.read1.side_effect = [b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
                                             b"data: [DONE]\n\n", b""]
            raw = json.dumps(self.fixture.request).encode()
            handler = object.__new__(br.Handler)
            handler.config, handler.command = self.fixture.config, "POST"
            handler.path = "/v1/messages" if anthropic else "/v1/chat/completions"
            handler.request_version, handler.requestline = "HTTP/1.1", ""
            handler.headers = {"Content-Length": str(len(raw))}
            if internal:
                handler.headers["X-Fusion-Over1M-No-Rescue"] = "1"
                handler.client_address = ("127.0.0.1", 1000)
            handler.rfile, handler.wfile = io.BytesIO(raw), io.BytesIO()
            handler.connection = None
            handler._poll_caller = Mock(return_value=False)
            handler.watch_caller = Mock()
            handler.do_POST()
            response = handler.wfile.getvalue()
            self.assertEqual(response.count(b"HTTP/"), 1)
            self.assertTrue(backend.closed)
            return response, client

    def test_early_json_and_sse_handoff_before_cache(self):
        for prompt, stream, anthropic in ((1_158_778, False, False), (1_158_780, True, False),
                                          (1_048_577, True, True), (1_158_779, False, True)):
            response, client = self.post(prompt=prompt, stream=stream, anthropic=anthropic)
            self.assertIn(b" 200 ", response)
            request = client.return_value.request
            request.assert_called_once()
            self.assertEqual(request.call_args.args[2], json.dumps(self.fixture.request).encode())
            self.assertEqual(request.call_args.args[3]["X-Fusion-Over1M-Orig-Tokens-Est"], str(prompt))
            self.assertFalse(self.fixture.config.over1m_cache.entries)

    def test_direct_engine_input_only_overflow(self):
        for stream in (True, False):
            response, client = self.post(direct=True, stream=stream)
            self.assertIn(b" 200 ", response)
            client.return_value.request.assert_called_once()
            self.assertFalse(self.fixture.config.over1m_cache.entries)
        for invalid in (dict(mismatch=True), dict(prompt=1048576), dict(internal=True)):
            self.fixture.config.over1m_cache = br.Over1MCache()
            response, client = self.post(direct=True, **invalid)
            self.assertIn(b" 400 ", response)
            client.assert_not_called()

    def test_disabled_recursive_and_unverified_fall_back_to_one_400(self):
        for case in (dict(mode=b"off"), dict(internal=True), dict(mismatch=True), dict(prompt=1048576)):
            self.fixture.config.over1m_cache = br.Over1MCache()
            response, client = self.post(**case)
            self.assertIn(b" 400 ", response)
            client.assert_not_called()
