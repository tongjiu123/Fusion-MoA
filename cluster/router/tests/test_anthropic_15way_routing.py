"""Offline tests of the actual /v1/messages handler and serialized bridge requests."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from ipaddress import ip_address
import json
from pathlib import Path
import re
from threading import Barrier
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from cluster.router import backup_router as router


HERE = Path(__file__).resolve().parents[1]
CONFIG = HERE / "backup_router.template.json"
DEFAULT = "fusion-moa-v0948-general"
GATEWAYS = {"node1-a": 19036, "node1-b": 19126, "node2-a": 19046, "node2-b": 19056}


def loopback(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def bridge_entries():
    path = HERE.parent / "gateway/adapters/claude_bridge/litellm.template.yaml"
    # The production files use one explicit block per model. Only inspect
    # deployment scalars here, keeping the router suite dependency-free.
    text = path.read_text(encoding="utf-8").split("litellm_settings:", 1)[0]
    for block in re.split(r"(?m)^\s*-\s+model_name:\s*", text)[1:]:
        name, params = block.split("\n", 1)
        yield name.strip().strip("'\""), {
            key: value.strip("'\"")
            for key, value in re.findall(r"(?m)^ +([a-z_]+): +([^\s#]+)", params)
        }


class DeploymentTests(unittest.TestCase):
    def test_all_aliases_have_the_right_bridge_and_gateway(self):
        cfg = router.Config(str(CONFIG))
        self.assertEqual(cfg.fusion_model, DEFAULT)
        self.assertEqual(len(cfg.fusion_peers), len(GATEWAYS))
        peers = {p.name: p for p in cfg.fusion_peers}
        self.assertEqual(set(peers), set(GATEWAYS))
        entries = list(bridge_entries())
        aliases = dict(entries)
        self.assertEqual(len(entries), len(GATEWAYS) + 1)
        self.assertEqual(set(aliases), {DEFAULT} | {"fusion-peer-" + n for n in GATEWAYS})
        for name, port in GATEWAYS.items():
            with self.subTest(peer=name):
                peer = peers[name]
                self.assertEqual(peer.anthropic_model, "fusion-peer-" + name)
                self.assertEqual(peer.anthropic, "http://127.0.0.1:19037/v1")
                self.assertEqual(peer.openai, f"http://127.0.0.1:{port}/v1")
                self.assertEqual(aliases[peer.anthropic_model]["api_base"], peer.openai)
        for alias, params in entries:
            with self.subTest(alias=alias):
                url = urlsplit(params["api_base"])
                self.assertTrue(loopback(url.hostname))
                self.assertEqual((url.scheme, url.path), ("http", "/v1"))
                if alias == DEFAULT:
                    self.assertEqual(url.port, 19036)
                self.assertEqual(params["model"], "openai/" + DEFAULT)
                self.assertEqual(params["api_key"], "local-gateway-placeholder")
                self.assertEqual(params["use_chat_completions_api"], "true")
                self.assertEqual(params["timeout"], "7200")
                self.assertGreaterEqual(int(params.get("max_tokens", 32768)), 32768)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        cfg = self.cfg = router.Config(str(CONFIG))
        cfg.api_keys = []
        cfg.capture_dir = None
        cfg.models = {"test": ("test", {"family": "glm"})}
        cfg.has_primary = False
        # Exercise the original 15-way concurrency case independently of the
        # four-peer deployment example. The last four synthetic peers drain.
        for i in range(15):
            name = "extra-%02d" % i
            cfg.fusion_peers.append(router.Peer(name, f"http://gateway{i}.test/v1",
                                                cfg.fusion_anthropic, anthropic_model="fusion-peer-" + name))
        self.peers = {p.name: p for p in cfg.fusion_peers}
        for p in cfg.fusion_peers:
            p.draining = Mock(return_value=p.name in {"extra-11", "extra-12", "extra-13", "extra-14"})
            p.load_url = p.metrics_url = None
            p._remote_load = Mock(return_value=0.0)
            p._health = {"active": 0, "queued": 0, "max_active": 16}
        self.calls = []
        self.failures = {}
        self.barrier = None
        for p in (patch.object(router, "log"), patch.object(router, "connect", self.connect),
                  patch.object(router, "read_thinking_policy", return_value="passthrough")):
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        for p in self.peers.values():
            self.assertEqual((p._inflight, p._inflight_extra_weight, p.inflight_giants()),
                             (0, 0, 0), p.name)

    def connect(self, base, path, timeout):
        # Only the transport is substituted. The router serializes each attempt
        # and processes the upstream HTTP status and response itself.
        conn = Mock()

        def request(method, target, body, headers):
            payload = json.loads(body)
            self.calls.append((base, target, payload))
            if self.barrier:
                self.barrier.wait(timeout=10)
            alias = payload["model"]
            status = self.failures.get(alias, 200)
            if status != 200:
                content, data = "application/json", b'{"error":{"message":"busy"}}'
            elif payload.get("stream"):
                events = [
                    {"type": "message_start", "message": {"model": alias}},
                    {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}},
                    {"type": "message_delta", "model": alias, "delta": {"stop_reason": "end_turn"}},
                    {"type": "message_stop"},
                ]
                content = "text/event-stream"
                data = "".join("event: %s\ndata: %s\n\n" % (e["type"], json.dumps(e))
                               for e in events).encode()
            else:
                content = "application/json"
                data = json.dumps({"model": alias, "content": [{"type": "text", "text": "ok"}]}).encode()
            response = BytesIO(data)
            response.status = status
            response.getheader = {"Content-Type": content}.get
            conn.getresponse.return_value = response

        conn.request.side_effect = request
        return conn, "/v1" + path

    def post(self, prompt="hello", **options):
        body = {"model": "test", "max_tokens": 32,
                "messages": [{"role": "user", "content": prompt}], **options}
        raw = json.dumps(body).encode()
        h = object.__new__(router.Handler)
        h.config = self.cfg
        h.command, h.path = "POST", "/v1/messages"
        h.request_version, h.requestline = "HTTP/1.1", ""
        h.headers = {"Content-Length": str(len(raw))}
        h.rfile, h.wfile = BytesIO(raw), BytesIO()
        h.connection = None
        h._poll_caller = Mock(return_value=False)
        h.watch_caller = Mock()
        h.do_POST()
        head, result = h.wfile.getvalue().split(b"\r\n\r\n", 1)
        self.assertEqual(head.split()[1], b"200", result[:200])
        self.assertNotIn(b"fusion-peer-", result)
        if body.get("stream"):
            events = [json.loads(line[5:]) for line in result.splitlines() if line.startswith(b"data:")]
            self.assertEqual([e["type"] for e in events],
                             ["message_start", "content_block_delta", "message_delta", "message_stop"])
            self.assertEqual(events[0]["message"]["model"], body["model"])
            self.assertEqual(events[2]["model"], body["model"])
        else:
            self.assertEqual(json.loads(result)["model"], body["model"])
        return h.capture_info

    def test_15_simultaneous_streams_use_all_eligible_aliases_at_equal_load(self):
        self.barrier = Barrier(15)
        with ThreadPoolExecutor(15) as pool:
            jobs = [pool.submit(self.post, "unique prompt %d" % i, stream=True) for i in range(15)]
            used = [job.result()["fusion_peer"] for job in jobs]
        eligible = [p for p in self.cfg.fusion_peers if not p.draining()]
        self.assertCountEqual(used, [p.name for p in eligible])
        self.assertCountEqual([(base, path, body["model"]) for base, path, body in self.calls],
                              [(p.anthropic, "/v1/messages", "fusion-peer-" + p.name) for p in eligible])

    def test_same_bridge_handoff_restores_requested_model_and_rechecks_moa(self):
        a, b = self.peers["node2-a"], self.peers["node2-b"]
        self.cfg.fusion_peers = [a, b]
        a._health["queued"] = 1
        b._remote_load.return_value = 1.0
        for code in (429, 500, 502):
            with self.subTest(code=code):
                self.failures = {"fusion-peer-node2-a": code}
                self.calls.clear()
                info = self.post(str(code), model="test-high", stream=code != 500)
                self.assertEqual(info["peers_away"], [a.name])
                self.assertEqual(info["fusion_peer"], b.name)
                self.assertNotIn("congestion_moa_skip", info)
                self.assertEqual([body["model"] for _, _, body in self.calls],
                                 ["fusion-peer-node2-a", "fusion-peer-node2-b"])
                self.assertTrue(all(base == a.anthropic for base, _, _ in self.calls))
                first, last = [body for _, _, body in self.calls]
                self.assertIs(first["metadata"]["moa"]["enabled"], False)
                self.assertEqual(last["metadata"]["moa"]["mode"], "auto")
                self.assertIsNot(last["metadata"]["moa"].get("enabled"), False)
                self.assertEqual(last["reasoning_effort"], "high")

    def test_thresholds_and_explicit_moa_precedence(self):
        peer = self.peers["node1-a"]
        self.cfg.fusion_peers = [peer]
        for active, queued, size, reason in ((3, 0, 1, ""), (4, 0, 1, "congestion_active"),
                                             (0, 1, 1, "congestion_queued"),
                                             (0, 0, 128 * 1024, "heavy_request_bytes")):
            with self.subTest(active=active, queued=queued, size=size):
                peer._health.update(active=active, queued=queued)
                prompt = "a" * size
                info = self.post(prompt)
                moa = self.calls[-1][2]["metadata"]["moa"]
                if reason:
                    self.assertTrue(info["congestion_moa_skip"].startswith(reason))
                    self.assertIs(moa["enabled"], False)
                else:
                    self.assertNotIn("congestion_moa_skip", info)
                    self.assertEqual(moa, {"mode": "auto"})
                for extra in ({"moa": {"mode": "always"}}, {"metadata": {"moa": {"mode": "always"}}}):
                    info = self.post(prompt, **extra)
                    self.assertNotIn("congestion_moa_skip", info)
                    body = self.calls[-1][2]
                    self.assertEqual((body.get("moa") or body["metadata"]["moa"])["mode"], "always")

    def test_missing_alias_falls_back_to_default(self):
        peer = router.Peer("legacy", "http://gateway.test/v1", "http://bridge.test/v1")
        peer._remote_load = Mock(return_value=0.0)
        self.cfg.fusion_peers = [peer]
        self.post(max_tokens=24000)
        payload = self.calls[0][2]
        self.assertEqual((payload["model"], payload["max_tokens"]), (DEFAULT, 24000))


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = router.Config(str(CONFIG))

    def test_budget_boundary_and_explicit_thinking(self):
        for limit, extra, disabled in (
            (1, {}, True), (router.SMALL_BUDGET_TOKENS - 1, {}, True),
            (router.SMALL_BUDGET_TOKENS, {}, False),
            (32, {"thinking": {"type": "enabled", "budget_tokens": 16}}, False),
            (32, {"chat_template_kwargs": {"enable_thinking": True}}, False),
        ):
            with self.subTest(limit=limit, extra=extra):
                body = router.to_fusion_anthropic({"max_tokens": limit, **extra}, "glm", self.cfg)
                self.assertEqual(body.get("chat_template_kwargs", {}).get("enable_thinking") is False,
                                 disabled)

    def test_suffixes_and_kimi_penalty_match_openai(self):
        for family in ("glm", "qwen", "kimi", "minimax"):
            for effort in ("low", "high", "none"):
                with self.subTest(family=family, effort=effort):
                    raw = {"model": "test-" + effort, "max_tokens": 4096}
                    expected = router.to_fusion_openai(raw, family, self.cfg, effort=effort)
                    actual = router.to_fusion_anthropic(raw, family, self.cfg, effort=effort)
                    for key in ("reasoning_effort", "chat_template_kwargs", "repetition_penalty"):
                        self.assertEqual(actual.get(key), expected.get(key), key)
        raw = {"model": "test", "repetition_penalty": 1.2}
        self.assertEqual(router.to_fusion_anthropic(raw, "kimi", self.cfg)["repetition_penalty"], 1.2)

    def test_images_in_anthropic_tool_results(self):
        image = {"type": "image", "source": {"type": "base64", "data": "AA=="}}
        content = [image, {"type": "tool_result", "content": [image, {"type": "text", "text": "x"}]},
                   {"type": "tool_result", "content": "plain text"}]
        self.assertEqual(router.count_request_images({"messages": [{"role": "user", "content": content}]}), 2)


if __name__ == "__main__":
    unittest.main()
