"""No model traffic. Verify overflow-only admission and fail-closed behavior."""
import io
from email.message import Message
import unittest
from unittest.mock import MagicMock, mock_open, patch

from cluster.router import backup_router as br


class RescueGateTests(unittest.TestCase):
    def setUp(self):
        self.h = MagicMock(spec=br.Handler)
        self.h.config.over1m_pool_tier.return_value = "green"
        self.h.headers = Message()
        self.h.wfile = io.BytesIO()
        self.h._headers_sent = False
        self.h._rescue_overflow = br.Handler._rescue_overflow.__get__(self.h)
        self.count = br.MAX_CONTEXT_TOKENS + br.OVER1M_SAFETY_MARGIN + 1
        self.path = "/chat/completions"
        self.raw = b'{"messages":[]}'
        self.status = (self.h, self.path, False, br.time.monotonic())
        self.reject = ("test", False, "too long", self.count, 20)
        client = patch.object(br.http.client, "HTTPConnection")
        self.client = client.start()
        self.addCleanup(client.stop)
        self.conn = self.client.return_value
        self.r = self.conn.getresponse.return_value.__enter__.return_value
        self.r.status = 200
        self.r.getheader.return_value = "application/json"
        self.r.getheaders.return_value = [("X-Fusion-Over1M-Strategy", "universal-rlm")]
        self.r.read.return_value = b'{"choices":[{"message":{"content":"answer"}}]}'

    def attempt(self, mode=b"auto", stream=False):
        with patch("builtins.open", mock_open(read_data=mode)):
            return self.h._rescue_overflow(self.path, self.raw, "test", stream, self.count)

    def test_unproven_unaffected(self):
        with patch("builtins.open") as marker:
            for n in (None, 0, br.MAX_CONTEXT_TOKENS, self.count - 1):
                self.assertFalse(self.h._rescue_overflow(self.path, self.raw, "test", False, n))
            marker.assert_not_called()
        self.client.assert_not_called()

    def test_hot_kill_and_missing(self):
        with patch("builtins.open", side_effect=FileNotFoundError):
            self.assertFalse(self.h._rescue_overflow(self.path, self.raw, "test", False, self.count))
        for mode in (b"off", b"", b"other"):
            self.assertFalse(self.attempt(mode))
        self.client.assert_not_called()
        for mode in (b"auto", b"rlm", b"mapreduce"):
            self.assertTrue(self.attempt(mode))
            self.assertEqual(self.conn.request.call_args.args[3]["X-Fusion-Over1M-Mode"], mode.decode())
        self.assertFalse(self.attempt(b"off"))
        self.assertEqual(self.conn.request.call_count, 3)

    def test_recursion_breaker(self):
        self.h.headers["X-Fusion-Over1M-No-Rescue"] = "1"
        self.assertFalse(self.attempt())
        self.client.assert_not_called()

    def test_cached_and_uncached_proven_branches(self):
        with patch("builtins.open", mock_open(read_data=b"auto")):
            for cached in (True, False):
                br.Handler.reject_over1m(*self.status, self.reject, from_cache=cached, raw=self.raw)
        self.assertEqual(self.h.send_response.call_count, 2)
        self.h.error.assert_not_called()
        self.assertEqual(self.client.call_args.args, ("127.0.0.1", 18049))
        self.assertTrue(0 < self.client.call_args.kwargs["timeout"] <= 310)
        self.assertEqual(self.conn.request.call_args.args[1:3], ("/v1/chat/completions", self.raw))
        self.assertNotIn("Authorization", self.conn.request.call_args.args[3])

    def test_rejection_and_empty_are_not_success(self):
        self.r.status = 400
        self.assertFalse(self.attempt())
        self.r.status = 200
        self.r.read.return_value = b""
        self.assertFalse(self.attempt())
        self.conn.request.side_effect = ConnectionRefusedError
        self.assertFalse(self.attempt())
        self.h.send_response.assert_not_called()

    def test_anthropic_stream(self):
        self.path = "/messages"
        self.r.getheader.return_value = "text/event-stream"
        self.r.read1.side_effect = [b": ping\n\n", b"event: message_stop\n\n", b""]
        self.assertFalse(self.attempt(stream=True))
        self.h.send_response.assert_not_called()
        self.r.read1.side_effect = [b'event: message_start\ndata: {"type":"message_start"}\n\n',
                                   b'event: message_stop\ndata: {"type":"message_stop"}\n\n', b""]
        self.assertTrue(self.attempt(stream=True))
        self.assertEqual(self.conn.request.call_args.args[1], "/v1/messages")
        self.assertIn(b"message_stop", self.h.wfile.getvalue())
