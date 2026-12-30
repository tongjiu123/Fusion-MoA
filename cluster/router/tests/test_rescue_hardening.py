"""Fault injection on the overlength branch only. No production endpoints."""
import http.client
import io
import json
import socket
import threading
import time
import unittest
from email.message import Message
from unittest.mock import Mock, mock_open, patch

from cluster.router import backup_router as br
import test_over1m_canary as canary


class RescueFaults(unittest.TestCase):
    def setUp(self):
        self.gate = canary.RescueGateTests()
        self.gate.setUp()
        self.addCleanup(self.gate.doCleanups)
        self.reply = self.gate.r
        self.handler = self.gate.h
        self.gate.raw = b"private input"
        logger = patch.object(br, "log")
        self.log = logger.start()
        self.addCleanup(logger.stop)

    def outcome(self, expected, committed=False):
        self.log.assert_called_once()
        fields = self.log.call_args.kwargs
        self.assertEqual(fields["route"], "over1m_sidecar")
        self.assertEqual(fields["outcome"], expected)
        self.assertIs(fields["committed"], committed)
        self.assertEqual(fields["protocol"], "anthropic" if self.gate.path == "/messages" else "openai")
        self.assertIn("strategy", fields)
        self.assertIn("status", fields)
        self.assertGreaterEqual(fields["total_seconds"], 0)
        self.assertNotIn("private", json.dumps(fields))
        self.log.reset_mock()

    def test_invalid_response_reverts_to_standard_error_and_logs_only_once(self):
        for payload in (b'{"choices":[{"message":', b'""', b'{}', b'{"choices":[]}',
                        b'{"choices":[{"message":{"content":" "}}]}',
                        b'{"choices":[{"message":{"content":"private"},"finish_reason":"length"}]}',
                        b'{"choices":[{"message":{"content":"private"}}],"usage":NaN}',
                        b'{"choices":[{"message":{"tool_calls":[{}]}}]}'):
            self.reply.read.return_value = payload
            with patch("builtins.open", mock_open(read_data=b"auto")):
                br.Handler.reject_over1m(*self.gate.status, self.gate.reject, raw=self.gate.raw)
            self.outcome("invalid_response")
            self.handler.send_response.assert_not_called()
            self.handler.error.assert_called_once_with(400, "invalid_request_error", "too long", False)
            self.handler.error.reset_mock()

    def test_declared_length_must_match_and_body_is_bounded(self):
        self.reply.getheaders.return_value = [("Content-Length", "20000")]
        self.assertFalse(self.gate.attempt())
        self.outcome("invalid_response")
        self.reply.getheaders.return_value = []
        with patch.object(br, "RESCUE_BODY_LIMIT", 16):
            self.assertFalse(self.gate.attempt())
            self.reply.read.assert_called_with(17)
        self.outcome("invalid_response")
        self.reply.read.side_effect = http.client.IncompleteRead(b"private")
        self.assertFalse(self.gate.attempt())
        self.outcome("invalid_response")
        self.handler.send_response.assert_not_called()

    def test_anthropic_blocks_and_openai_tool_success(self):
        self.gate.path = "/messages"
        for body in (b'{"content":[]}', b'{"content":[{}]}', b'{"content":[{"type":"text","text":""}]}'):
            self.reply.read.return_value = body
            self.assertFalse(self.gate.attempt())
            self.outcome("invalid_response")
        self.reply.read.return_value = b'{"content":[{"type":"text","text":"private"}]}'
        self.assertTrue(self.gate.attempt())
        self.outcome("ok", True)
        self.gate.path = "/chat/completions"
        call = {"type": "function", "id": "a", "function": {"name": "a", "arguments": "{}"}}
        body = json.dumps({"choices": [{"message": {"content": None, "tool_calls": [call]}}]}).encode()
        self.reply.read.return_value = body
        self.assertTrue(self.gate.attempt())
        self.handler.send_header.assert_any_call("Content-Length", str(len(body)))
        self.outcome("ok", True)

    def test_sse_rejects_comments_errors_and_eof_before_commit(self):
        self.reply.getheader.return_value = "text/event-stream"
        for first in (b"", b": keepalive\n\n", b" \n: ping\n\ndata: {}\n\n",
                      b"event: error\n\n", b"data: [DONE]\n\n", b'data: {"error":{}}\n\n',
                      b"wrong\n\n", b"  data:"):
            self.reply.read1.side_effect = [first, b""]
            self.assertFalse(self.gate.attempt(stream=True))
            self.outcome("invalid_response")
        self.handler.send_response.assert_not_called()
        self.assertFalse(self.handler.wfile.getvalue())

    def test_anthropic_split_event_waits_for_real_start_data(self):
        self.gate.path = "/messages"
        self.reply.getheader.return_value = "text/event-stream"
        for payload in (b"", b"data: {}\n\n", b'data: {"type":"error"}\n\n'):
            self.reply.read1.side_effect = [b"event: message_start\n", payload, b""]
            self.assertFalse(self.gate.attempt(stream=True))
            self.outcome("invalid_response")
        self.handler.send_response.assert_not_called()
        self.reply.read1.side_effect = [b"eve", b"nt: message_start\n", b'data: {"type":"message_start"}\n\n',
                                        b'event: message_stop\ndata: {"type":"message_stop"}\n\n', b""]
        self.assertTrue(self.gate.attempt(stream=True))
        self.outcome("ok", True)

    def test_sse_split_frame_and_truncated_after_commit_no_retry(self):
        self.reply.getheader.return_value = "text/event-stream"
        chunks = [b"  \n", b"da", b'ta: {"choices":[{"delta":{"content":"private"}}]}\n\n']
        self.reply.read1.side_effect = chunks + [b"data: [DO", b"NE]\n\n", b""]
        self.assertTrue(self.gate.attempt(stream=True))
        self.assertTrue(self.handler.wfile.getvalue().endswith(b"data: [DONE]\n\n"))
        self.outcome("ok", True)
        self.reply.read1.side_effect = chunks + [b""]
        self.assertTrue(self.gate.attempt(stream=True))
        self.outcome("invalid_response", True)
        self.handler.error.assert_not_called()

    def test_all_statuses_are_redacted(self):
        self.assertFalse(self.gate.attempt(b"off"))
        self.outcome("disabled")
        self.handler.headers["X-Fusion-Over1M-No-Rescue"] = "1"
        self.assertFalse(self.gate.attempt())
        self.outcome("recursion_blocked")
        del self.handler.headers["X-Fusion-Over1M-No-Rescue"]
        for status, label in ((429, "busy"), (400, "rejected"), (500, "rejected")):
            self.reply.status = status
            self.assertFalse(self.gate.attempt())
            self.outcome(label)
        self.gate.conn.request.side_effect = ConnectionRefusedError("private")
        self.assertFalse(self.gate.attempt())
        self.outcome("connect_error")
        self.gate.conn.request.side_effect = TimeoutError("private")
        self.assertFalse(self.gate.attempt())
        self.outcome("timeout")
        self.gate.conn.request.side_effect = None
        self.reply.status = 200
        self.reply.getheaders.return_value = [("X-Fusion-Over1M-Strategy", "private")]
        self.handler.wfile = Mock()
        self.handler.wfile.write.side_effect = BrokenPipeError("private")
        self.assertTrue(self.gate.attempt())
        self.outcome("client_disconnect", True)


class RescueSockets(unittest.TestCase):
    def test_deadline_interrupts_blocked_delivery_after_commit(self):
        caller, client = socket.socketpair()
        with caller, client:
            caller.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
            handler = object.__new__(br.Handler)
            handler.headers = Message()
            handler.connection = caller
            handler.wfile = Mock()
            handler.wfile.write = caller.sendall
            handler.send_response = handler.send_header = handler.end_headers = Mock()
            with patch("builtins.open", mock_open(read_data=b"auto")), \
                 patch.object(br.http.client, "HTTPConnection") as factory, \
                 patch.object(br, "RESCUE_TIMEOUT", 0.2), patch.object(br, "log") as log:
                reply = factory.return_value.getresponse.return_value.__enter__.return_value
                reply.status = 200
                reply.getheader.return_value = "application/json"
                reply.read.return_value = json.dumps(
                    {"choices": [{"message": {"content": "x" * (1 << 20)}}]}).encode()
                started = time.monotonic()
                self.assertTrue(handler._rescue_overflow("/chat/completions", b"{}", "model", False,
                                                         br.MAX_CONTEXT_TOKENS + br.OVER1M_SAFETY_MARGIN + 1))
                self.assertLess(time.monotonic() - started, 0.8)
                log.assert_called_once()
                self.assertEqual(log.call_args.kwargs["outcome"], "timeout")
                self.assertTrue(log.call_args.kwargs["committed"])

    def test_deadline_interrupts_trickled_headers_and_body_and_client_disconnect(self):
        for prelude, disconnect in ((b"HTTP/1.0 200 OK\r\nX-Test: ", False),
                                    (b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n", False),
                                    (b"HTTP/1.0 200 OK\r\nX-Test: ", True)):
            peer, sidecar = socket.socketpair()
            caller, client = socket.socketpair()
            with peer, sidecar, caller, client:
                handler = object.__new__(br.Handler)
                handler.headers = Message()
                handler.wfile = io.BytesIO()
                handler.connection = caller
                handler.send_response = Mock()
                conn = http.client.HTTPConnection("localhost")
                conn.connect = lambda: setattr(conn, "sock", peer)
                def trickle():
                    try:
                        sidecar.recv(4096)
                        sidecar.sendall(prelude)
                        if disconnect:
                            client.close()
                        for _ in range(100):
                            sidecar.sendall(b"x")
                            time.sleep(0.01)
                    except OSError:
                        pass
                thread = threading.Thread(target=trickle, daemon=True)
                thread.start()
                with patch("builtins.open", mock_open(read_data=b"auto")), \
                     patch.object(br.http.client, "HTTPConnection", return_value=conn), \
                     patch.object(br, "RESCUE_TIMEOUT", 0.25), patch.object(br, "log") as log:
                    started = time.monotonic()
                    sent = handler._rescue_overflow("/chat/completions", b"{}", "model", False,
                                                    br.MAX_CONTEXT_TOKENS + br.OVER1M_SAFETY_MARGIN + 1)
                    self.assertLess(time.monotonic() - started, 0.8)
                    self.assertEqual(sent, disconnect)
                    handler.send_response.assert_not_called()
                    log.assert_called_once()
                    self.assertEqual(log.call_args.kwargs["outcome"],
                                     "client_disconnect" if disconnect else "timeout")
                thread.join(0.5)
                self.assertFalse(thread.is_alive())
