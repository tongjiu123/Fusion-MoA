"""Offline /messages dispatch, counting and overflow replay regressions."""
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router


class BridgeHardeningTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "backup_router.template.json"
        self.config = cfg = router.Config(str(path))
        cfg.api_keys, cfg.capture_dir, cfg.has_primary = [], None, False
        cfg.models = {"test": ("test", {"family": "glm"})}
        cfg.fusion_peers = []
        for index, host in enumerate(("a", "a", "a", "b")):
            p = router.Peer("p%d" % index, "http://gateway%d.test" % index,
                            "http://%s.test/v1" % host)
            p.anthropic_model = p.name
            p._remote_load = Mock(return_value=index)
            cfg.fusion_peers.append(p)
        self.request = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
        self.bases = []
        self.statuses = []
        for mock in (patch.object(router, "log"), patch.object(router, "connect", self.connect),
                     patch.object(router, "read_thinking_policy", return_value="passthrough")):
            mock.start()
            self.addCleanup(mock.stop)

    def connect(self, base, path, timeout):
        self.bases.append(base)
        status = self.statuses.pop(0)
        if isinstance(status, Exception):
            raise status
        content_type = "application/json"
        if status == "stream_reset":
            status, content_type, data = 200, "text/event-stream", b""
        elif path.endswith("count_tokens"):
            data = b'{"input_tokens":34}'
        elif status == 200:
            data = b'{"content":[{"type":"text","text":"ok"}]}'
        else:
            data = b'{"error":{"message":"unavailable"}}'
        response = BytesIO(data)
        response.status = status
        response.getheader = {"Content-Type": content_type}.get
        conn = Mock()
        conn.getresponse.return_value = response
        return conn, path

    def post(self, count=False, disconnected=False, origin=None):
        raw = json.dumps(self.request).encode()
        h = object.__new__(router.Handler)
        h.config, h.command = self.config, "POST"
        h.path = "/v1/messages" + ("/count_tokens" if count else "")
        h.request_version, h.requestline = "HTTP/1.1", ""
        h.headers = {"Content-Length": str(len(raw))}
        if origin:
            h.client_address = (origin, 1234)
            h.path = "/v1/chat/completions"
            h.headers["X-Fusion-Over1M-No-Rescue"] = "1"
        h.rfile, h.wfile = BytesIO(raw), BytesIO()
        h.connection = None
        h._poll_caller = (lambda upstream: upstream.cancel()) if disconnected else Mock(return_value=False)
        h.watch_caller = Mock()
        h.do_POST()
        for p in self.config.fusion_peers:
            self.assertEqual(p._inflight, 0)
        return h

    def test_cross_bridge_before_same_bridge_alias_on_server_or_connection_failure(self):
        for code in (500, 502, 503, 504, 529, ConnectionRefusedError(), "stream_reset"):
            with self.subTest(code=code):
                self.config._affinity.clear()
                self.bases.clear()
                self.statuses = [code, 200]
                h = self.post()
                self.assertEqual(self.bases, ["http://a.test/v1", "http://b.test/v1"])
                self.assertEqual(self.config.recall_peer(h.affinity_key), "p3")
                self.assertEqual(self.config.claim_turn1_seed(h.affinity_key), "p3")

    def test_failure_does_not_write_affinity_or_seed(self):
        self.statuses = [500, 500, 500]
        h = self.post()
        self.assertEqual(h.capture_info["internal_status"], 500)
        self.assertIsNone(self.config.recall_peer(h.affinity_key))
        self.assertIsNone(self.config.claim_turn1_seed(h.affinity_key))
        h = self.post(disconnected=True)
        self.assertEqual(h.capture_info["internal_status"], 499)
        self.assertIsNone(self.config.recall_peer(h.affinity_key))
        self.assertIsNone(self.config.claim_turn1_seed(h.affinity_key))

    def test_count_tokens_honors_auth_and_skips_bridge(self):
        self.request.update(system=[{"type": "text", "text": "rules"}],
                            tools=[{"name": "lookup", "input_schema": {"type": "object"}}])
        tokenizer = Mock()
        render = Mock(return_value=23)
        with patch.object(router, "over1m_tokenizer", return_value=tokenizer), \
                patch.object(router, "_prompt_counter", return_value=render):
            h = self.post(count=True)
            head, data = h.wfile.getvalue().split(b"\r\n\r\n", 1)
            self.assertEqual(head.split()[1], b"200")
            self.assertEqual(json.loads(data), {"input_tokens": 23})
            messages, options, encoder, path = render.call_args.args
            self.assertEqual(messages, [{"role": "system", "content": "rules"},
                                        {"role": "user", "content": "hello"}])
            self.assertEqual(options["tools"][0]["function"]["parameters"], {"type": "object"})
            self.assertIs(encoder, tokenizer)
            self.assertEqual(path, router.OVER1M_TOKENIZER_PATH)
            self.config.api_keys = [object()]
            with patch.object(router.Handler, "authorized", return_value=False):
                self.assertIn(b" 400 ", self.post(count=True).wfile.getvalue())
            render.assert_called_once()
        self.assertFalse(self.bases)
        self.assertFalse(self.config._affinity)

    def test_sidecar_loopback_preserves_late_instruction_roles_only_for_local_calls(self):
        self.request["messages"] = [{"role": role, "content": "z" * 18100}
                                    for role in ("system", "developer", "system", "user")]
        with patch.object(router.Handler, "relay_fusion", return_value=(200, None)) as relay:
            self.post(origin="127.0.0.1")
            self.assertEqual(relay.call_args.args[1]["messages"], self.request["messages"])
            self.post(origin="192.0.2.1")
            self.assertEqual(relay.call_args.args[1]["messages"][2]["role"], "user")

    def test_tool_history_is_rendered_as_tool_calls_and_results(self):
        self.request["messages"].extend([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "lookup", "input": {"q": 3}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "ok"}]}])
        render = Mock(return_value=53)
        with patch.object(router, "over1m_tokenizer", return_value=Mock()), \
                patch.object(router, "_prompt_counter", return_value=render):
            self.assertIn(b'"input_tokens": 53', self.post(count=True).wfile.getvalue())
        messages = render.call_args.args[0]
        self.assertEqual(messages[1]["tool_calls"][0]["function"]["arguments"], {"q": 3})
        self.assertEqual(messages[2], {"role": "tool", "tool_call_id": "a", "content": "ok"})

    def test_exotic_or_visual_input_and_unavailable_tokenizer_use_legacy_count(self):
        for block in ({"type": "image"}, {"type": "document"},
                      {"type": "tool_result", "content": [{"type": "image"}]}):
            self.request["messages"][0]["content"] = [block]
            with patch.object(router, "_prompt_counter") as counter:
                self.statuses = [200]
                h = self.post(count=True)
                counter.assert_not_called()
                self.assertIn(b'"input_tokens": 34', h.wfile.getvalue())
        self.request["messages"][0]["content"] = "hi"
        with patch.object(router, "over1m_tokenizer", return_value=None):
            self.statuses = [200]
            self.assertIn(b'"input_tokens": 34', self.post(count=True).wfile.getvalue())

    def test_exact_shim_overflow_replay_only_trusts_verified_input_count(self):
        msg = ("This model's maximum context length is 1048576 tokens. However, you requested "
               "128 output tokens and your prompt contains at least 1300000 input tokens, "
               "for a total of at least 1300128 tokens. Please reduce the length of the "
               "input prompt or the number of requested output tokens. "
               "(parameter=input_tokens, value=1300000) The prompt alone is 251424 tokens over "
               "the window, so no output budget can make it fit.")
        self.assertEqual(router.confirmed_overflow_count(msg), 1300000)
        def reject(h, *args, **kwargs):
            h.record_over1m_error(400, msg)
            return 400, None
        with patch.object(router.Handler, "relay_fusion", reject), \
                patch.object(router.Handler, "_rescue_overflow", return_value=False) as rescue:
            self.post()
            rescue.assert_not_called()
            self.post()
            self.assertEqual(rescue.call_args.args[-1], 1300000)
        for invalid in (msg[:150], msg.replace("value=1300000", "value=1200000"),
                        msg.replace("251424", "123"), msg.replace("1300128", "9999999"),
                        "untrusted: " + msg):
            self.assertIsNone(router.confirmed_overflow_count(invalid))


if __name__ == "__main__":
    unittest.main()
