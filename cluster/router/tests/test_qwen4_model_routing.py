import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from test_router_audit_fixes import make_handler, read_wire_response


HERE = Path(__file__).resolve().parents[1]
QWEN4 = "qwen4-35b-a3b"
FUSION = "fusion-moa-v0948-general"
PLACEHOLDER_KEY = "REPLACE_WITH_YOUR_API_KEY"
MODELS = {
    "kimi-k3.1-pro": "kimi",
    "kimi-k3": "kimi",
    "glm-5.3": "glm",
    "deepseek-flash": "deepseek",
    QWEN4: "qwen",
    "kimi-k3.2-flash": "kimi",
    "minimax-m4": "minimax",
}
QWEN4_VARIANTS = (
    "QWEN4-35B-A3B",
    "Qwen/Qwen4-35B-A3B",
    "alibaba/qwen4-35b-a3b",
    "dashscope/qwen4-35b-a3b",
    "openrouter/qwen/qwen4-35b-a3b",
    "Qwen4_35B_A3B_Instruct",
    "qwen4 35b a3b",
    "qwen4--35b-a3b",
    "qwen4-35b-a3b:free",
    "qwen4-35b-a3b[1m]",
    "qwen4-35b-a3b-none",
    "qwen4-35b-a3b-low",
    "qwen4-35b-a3b-high",
    "qwen4-35b-a3b-1212",
    "qwen4-35b-a3b-2507",
    "qwen4-35b-a3b-20261204",
    "qwen4-35b-a3b-instruct-2026-12-10",
    "Qwen/Qwen4-35B-A3B-2507",
    "alibaba/qwen4-35b-a3b-20261204",
    "dashscope/qwen4-35b-a3b-instruct-2026-12-10",
)
UNSUPPORTED_MODELS = (
    "qwen3.6-flash",
    "qwen3.6-35b-a3b",
    "qwen3.8-27b",
    "qwen2.5-72b",
    "gpt-5",
    "claude-sonnet-4",
    "claude-3-5-sonnet",
    "unknown-model",
    "dashscope/Qwen3.6_35B_A3B-2507",
    "alibaba/qwen4-32b-a3b-20261204",
)


class Qwen4ModelRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = HERE / "backup_router.template.json"
        cls.settings = json.loads(path.read_text(encoding="utf-8"))
        cls.config = router.Config(path)

    def test_real_config_registers_qwen4_on_the_existing_fusion_pool(self):
        models = self.settings["models"]
        self.assertEqual(list(models), list(MODELS))
        self.assertTrue(self.settings["api_keys"] == [PLACEHOLDER_KEY],
                        "router config must contain only the redacted API key placeholder")
        self.assertEqual(self.config.fusion_model, FUSION)
        self.assertEqual(len(self.config.fusion_peers), 4)
        for name, family in MODELS.items():
            with self.subTest(name=name):
                self.assertEqual(models[name]["family"], family)
                self.assertEqual(models[name]["primary"], {})
                self.assertEqual(self.config.lookup(name), (name, models[name]))

    def test_foreground_model_routing_without_background_lane(self):
        settings = json.loads((HERE / "backup_router.template.json").read_bytes())
        scavenger = settings["fusion"].pop("over1m_scavenger")
        self.assertEqual(scavenger["name"], "d16")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "router.json"
            path.write_text(json.dumps(settings), encoding="utf-8")
            config = router.Config(path)
        self.assertEqual(self.config.models, config.models)
        for name in (*self.config.models, *QWEN4_VARIANTS, *UNSUPPORTED_MODELS):
            self.assertEqual(self.config.lookup(name), config.lookup(name))

    def test_qwen4_lookup_accepts_all_aliases_and_variants(self):
        model = self.settings["models"][QWEN4]
        for name in [QWEN4, *model["aliases"], *QWEN4_VARIANTS]:
            with self.subTest(name=name):
                self.assertEqual(self.config.lookup(name), (QWEN4, model))

    def test_lookup_rejects_other_models(self):
        for name in UNSUPPORTED_MODELS:
            with self.subTest(name=name):
                self.assertIsNone(self.config.lookup(name))

    def test_an_explicit_snapshot_alias_wins_over_date_stripping(self):
        snapshot = f"{QWEN4}-2026-12-04"
        explicit = self.config.lookup("deepseek-flash")
        with patch.dict(self.config.models, {snapshot: explicit}):
            self.assertEqual(self.config.lookup(f"openrouter/qwen/{snapshot}"), explicit)
            self.assertEqual(self.config.lookup("qwen4_35b_a3b_2026_12_04"), explicit)

    def test_models_endpoint_lists_canonical_qwen4_on_both_protocols(self):
        for anthropic in (False, True):
            with self.subTest(anthropic=anthropic):
                header = (f"x-api-key: {PLACEHOLDER_KEY}\r\nanthropic-version: 2023-06-01\r\n"
                          if anthropic else f"Authorization: Bearer {PLACEHOLDER_KEY}\r\n")
                request = f"GET /v1/models HTTP/1.1\r\nHost: router.test\r\n{header}\r\n".encode()
                handler = make_handler(self.config, request)
                handler.handle_one_request()
                status, payload = read_wire_response(handler)
                self.assertEqual(status, 200)
                rows = {row["id"]: row for row in json.loads(payload)["data"]}
                self.assertTrue(set(MODELS).issubset(rows))
                self.assertIn(f"qwen/{QWEN4}", rows)
                if anthropic:
                    self.assertEqual(rows[QWEN4]["display_name"], QWEN4)
                else:
                    self.assertEqual(rows[QWEN4]["root"], QWEN4)

    def test_post_routes_to_fusion_and_preserves_requested_name(self):
        requested = "Qwen/Qwen4-35B-A3B-2507"
        for path, anthropic in (("/v1/chat/completions", False), ("/v1/messages", True)):
            with self.subTest(path=path):
                payload = json.dumps({"model": requested,
                                      "messages": [{"role": "user", "content": "hello"}]}).encode()
                request = (
                    f"POST {path} HTTP/1.1\r\nHost: router.test\r\n"
                    f"Authorization: Bearer {PLACEHOLDER_KEY}\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n"
                ).encode() + payload
                handler = make_handler(self.config, request)
                handler.relay_fusion = Mock(return_value=(200, None))
                handler.try_primary = Mock()
                with patch.object(self.config, "capture_dir", None), \
                        patch.object(router, "read_thinking_policy", return_value="passthrough"), \
                        patch.object(router, "log"):
                    handler.handle_one_request()
                handler.try_primary.assert_not_called()
                handler.relay_fusion.assert_called_once()
                relay_path, body, echo_name, family, stream, use_anthropic, _ = (
                    handler.relay_fusion.call_args[0]
                )
                self.assertEqual(relay_path, path[len("/v1"):])
                self.assertEqual((echo_name, family, stream, use_anthropic),
                                 (requested, "qwen", False, anthropic))
                self.assertEqual(body["model"], FUSION)
                self.assertEqual(body["metadata"]["served_as"], requested)

    def test_request_translation_preserves_model_identity_and_thinking_controls(self):
        cases = (
            (QWEN4, {"thinking": {"type": "disabled"}}, False, None),
            (f"qwen/{QWEN4}", {"thinking": {"type": "enabled", "budget_tokens": 1024}}, True, "low"),
            (f"{QWEN4}-none", {}, False, None),
            ("qwen4 35b a3b", {"chat_template_kwargs": {"enable_thinking": False}}, False, None),
            (f"{QWEN4}[1m]", {"chat_template_kwargs": {"enable_thinking": True}}, True, None),
        )
        for translate in (router.to_fusion_openai, router.to_fusion_anthropic):
            for requested, controls, enabled, effort in cases:
                with self.subTest(protocol=translate.__name__, requested=requested):
                    body = translate({"model": requested, **controls}, "qwen", self.config)
                    self.assertEqual(body["model"], FUSION)
                    self.assertEqual(body["metadata"]["served_as"], requested)
                    self.assertIs(body["chat_template_kwargs"]["enable_thinking"], enabled)
                    self.assertEqual(body.get("reasoning_effort"), effort)
                    self.assertNotIn("thinking", body)

    def test_response_translation_echoes_exact_model_and_cached_tokens(self):
        for requested in (QWEN4, "Qwen/Qwen4-35B-A3B-2507"):
            for fix in (router.fix_openai_object, router.fix_anthropic_object):
                with self.subTest(protocol=fix.__name__, requested=requested):
                    response = {"model": FUSION, "usage": {
                        "prompt_tokens": 256, "prompt_tokens_details": {"cached_tokens": 128},
                    }}
                    if fix is router.fix_openai_object:
                        result = fix(response, requested, "qwen")
                    else:
                        result = fix(response, requested)
                    self.assertEqual(result["model"], requested)
                    self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 128)

    def test_anthropic_stream_model_echoes_exact_requested_name(self):
        requested = "Qwen/Qwen4-35B-A3B-2507"
        event = {"type": "message_start", "message": {
            "model": FUSION, "usage": {"prompt_tokens_details": {"cached_tokens": 128}},
        }}
        message = router.fix_anthropic_object(event, requested)["message"]
        self.assertEqual(message["model"], requested)
        self.assertEqual(message["usage"]["prompt_tokens_details"]["cached_tokens"], 128)
