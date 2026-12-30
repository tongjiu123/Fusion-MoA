"""Exercise entrance routing with the real catalog and in-memory HTTP peers."""
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from test_router_audit_fixes import make_handler, read_wire_response


HERE = Path(__file__).resolve().parents[1]
KIMI, MINI = "kimi-k3.2-flash", "minimax-m4"
FAMILIES = {KIMI: "kimi", MINI: "minimax"}
DISPLAY = {KIMI: "K3.2 Flash", MINI: "MiniMax M4"}
ALIASES = {
    KIMI: {
        "moonshotai/kimi-k3.2-flash", "moonshot/kimi-k3.2-flash", "kimi/kimi-k3.2-flash",
        "kimi-k3.2-flash-preview", "kimi-k3.2-flash-exp", "kimi-k3.2-flash-thinking",
        "kimi-k3.2-flash-instruct", "kimi-k3.2-flash-highspeed", "kimi-k3.2-flash-turbo",
        "kimi-k3.2-flash-1m", "kimi-k3.2-flash-latest", "kimi-k3.2", "moonshotai/kimi-k3.2",
        "kimi-k3.2-preview", "kimi-k3.2-latest", "k3.2-flash", "k3.2", "k32-flash",
        "kimi-k32-flash", "kimi-k3-2-flash", "k3-2-flash", "kimi-flash", "kimi-flash-latest",
    },
    MINI: {
        "minimax/minimax-m4", "minimaxi/minimax-m4", "minimax-m4-highspeed", "minimax-m4-fast",
        "minimax-m4-flash", "minimax-m4-pro", "minimax-m4-plus", "minimax-m4-lite",
        "minimax-m4-lightning", "minimax-m4-turbo", "minimax-m4-thinking", "minimax-m4-instruct",
        "minimax-m4-preview", "minimax-m4-exp", "minimax-m4-chat", "minimax-m4-latest",
        "minimax-m4-1m", "minimax-m4-256k", "minimax-m4.0", "minimax-m4.0-highspeed",
        "minimaxm4", "minimax-latest",
    },
}
VENDOR = {"tokens_to_generate": 64, "reasoning_split": True, "mask_sensitive_info": False,
          "group_id": "sample", "reply_constraints": {"sender_type": "BOT"}}
USER = {"role": "user", "content": "Check the weather."}
OPENAI_HISTORY = [
    USER,
    {"role": "assistant", "content": None,
     "reasoning_details": [{"text": "look"}, {"summary": " up"}, None, {"text": 12}],
     "tool_calls": [{"id": "c1", "type": "function",
                     "function": {"name": "weather", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
]
REDACTED = {"type": "redacted_thinking", "data": "opaque"}
ANTHROPIC_HISTORY = [
    USER,
    {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "look up", "signature": "sample"}, REDACTED,
        {"type": "text", "text": "Checking."},
        {"type": "tool_use", "id": "c1", "name": "weather", "input": {}},
    ]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "sunny"}]},
]


def fusion_connection(anthropic, stream):
    if anthropic:
        reply = {"model": "backend", "usage": {"input_tokens": 64, "cache_read_input_tokens": 32},
                 "content": [{"type": "text", "text": "sunny"}]}
        events = [{"type": "message_start", "message": dict(reply, content=[])},
                  {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "sunny"}},
                  {"type": "message_stop"}]
    else:
        reply = {"model": "backend", "usage": {"prompt_tokens": 96,
                                               "prompt_tokens_details": {"cached_tokens": 32}},
                 "choices": [{"message": {"content": "sunny"}}]}
        events = [{"model": "backend", "choices": [{"delta": {"content": "sunny"}}]},
                  dict(reply, choices=[])]
    payload = json.dumps(reply)
    if stream:
        payload = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        if not anthropic:
            payload += "data: [DONE]\n\n"
    response = BytesIO(payload.encode())
    response.status = 200
    response.getheader = {"Content-Type": "text/event-stream" if stream else "application/json"}.get
    conn = Mock()
    conn.getresponse.return_value = response
    return conn


class K32FlashMiniMaxTests(unittest.TestCase):
    def setUp(self):
        self.config = router.Config(HERE / "backup_router.template.json")
        self.config.api_keys = []
        self.config.capture_dir = None
        self.peer = router.Peer("test", "http://gateway.test/v1", "http://bridge.test/v1")
        self.config.fusion_peers = [self.peer]

    def request(self, path, body=None, *, anthropic=False):
        raw = json.dumps(body).encode() if body is not None else b""
        method = "POST" if raw else "GET"
        header = "anthropic-version: 2023-06-01\r\n" if anthropic else ""
        wire = (f"{method} {path} HTTP/1.1\r\nHost: router.test\r\n{header}"
                f"Content-Length: {len(raw)}\r\n\r\n").encode() + raw
        handler = make_handler(self.config, wire)
        with patch.object(router, "log"), patch.object(router, "read_thinking_policy",
                                                       return_value="default-off-cap-low"):
            handler.handle_one_request()
        return read_wire_response(handler)

    def test_public_catalog_and_scavenger(self):
        config = json.loads((HERE / "backup_router.template.json").read_bytes())
        self.assertEqual(config["api_keys"], ["REPLACE_WITH_YOUR_API_KEY"])
        self.assertEqual(config["fusion"]["over1m_scavenger"]["name"], "d16")
        for model in config["models"].values():
            self.assertFalse(any(alias.startswith("ts-") for alias in model["aliases"]))

    def test_aliases_and_variants(self):
        variants = {KIMI: ["Kimi K3.2 Flash", "moonshotai/kimi-k3.2-flash-20261229",
                           "moonshot/kimi-k3.2-flash:free", "kimi/kimi-k3.2-flash[1m]"],
                    MINI: ["minimax_m4", "openrouter/minimax/minimax-m4:nitro",
                           "minimaxi/minimax-m4-highspeed-2026-12-29"]}
        for name, family in FAMILIES.items():
            canonical, model = self.config.lookup(name)
            self.assertEqual((canonical, model["family"], model["primary"]), (name, family, {}))
            self.assertTrue(ALIASES[name].issubset(model["aliases"]))
            names = [name, DISPLAY[name], "  " + DISPLAY[name].upper() + "  ",
                     *variants[name], *model["aliases"]]
            for suffix in ("[1m]", ":free", ":nitro", "-none", "-low", "-medium", "-high", "-max",
                           "-20261229", "-2026-12-29", "-1229", "-20261229-high[1m]:free"):
                names.append(name + suffix)
            for requested in names:
                with self.subTest(requested=requested):
                    self.assertEqual(self.config.lookup(requested), (name, model))

    def test_unknown_models_never_reach_a_peer(self):
        with patch.object(router, "connect") as connect:
            for name in ("kimi-k2", "kimi-k2.5", "minimax-m1", "minimax-m2", "minimax-m2.5",
                         "minimax-01", "abab6.5s-chat", "qwen3.6-flash", "gpt-5", "claude-sonnet-4"):
                self.assertIsNone(self.config.lookup(name))
                for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
                    with self.subTest(model=name, path=path):
                        status, raw = self.request(path, {"model": name, "messages": [USER]})
                        self.assertEqual((status, json.loads(raw)["error"]["type"]), (404, "model_not_found"))
            connect.assert_not_called()

    def test_health_and_both_catalogs(self):
        with patch.object(router.Handler, "_health_probe_states", return_value=("ok", "ok")):
            status, raw = self.request("/health")
        self.assertEqual(status, 200)
        for name, family in FAMILIES.items():
            self.assertEqual(json.loads(raw)["models"][name], {"family": family, "primary": False})
        for anthropic in (False, True):
            status, raw = self.request("/v1/models", anthropic=anthropic)
            self.assertEqual(status, 200)
            rows = {row["id"]: row for row in json.loads(raw)["data"]}
            for name, aliases in ALIASES.items():
                for alias in aliases | {name}:
                    if anthropic:
                        self.assertEqual(rows[alias]["display_name"], alias)
                    else:
                        self.assertEqual(rows[alias]["root"], name)

    def test_vendor_options_identity_and_budgets(self):
        for translate in (router.to_fusion_openai, router.to_fusion_anthropic):
            for name, family in FAMILIES.items():
                for requested in (DISPLAY[name], name + "[1m]"):
                    body = translate({"model": requested, **VENDOR}, family, self.config)
                    self.assertEqual(body["metadata"]["served_as"], requested)
                    self.assertEqual(body["max_tokens"], 64)
                    self.assertTrue(VENDOR.keys().isdisjoint(body))
                for effort in ("none", "low", "high", "max"):
                    body = translate({"model": name + "-" + effort}, family, self.config)
                    if effort == "none" and name == MINI:
                        self.assertIs(body["chat_template_kwargs"]["enable_thinking"], False)
                    else:
                        self.assertEqual(body["reasoning_effort"], "low" if effort == "none" else effort)
            self.assertEqual(translate(dict(VENDOR, max_tokens=42), "minimax", self.config)["max_tokens"], 42)
            for bad in (True, 0, -1, "64", 1.5, None):
                body = translate({"tokens_to_generate": bad}, "minimax", self.config)
                self.assertNotIn("max_tokens", body)
                self.assertNotIn("tokens_to_generate", body)
            for kind in ("enabled", "disabled"):
                thinking = {"type": kind}
                if kind == "enabled":
                    thinking["budget_tokens"] = 1024
                body = translate({"thinking": thinking}, "minimax", self.config)
                self.assertIs(body["chat_template_kwargs"]["enable_thinking"], kind == "enabled")
                self.assertNotIn("thinking", body)
                if kind == "enabled":
                    self.assertEqual(body["reasoning_effort"], "low")
        for value in (None, 12):
            body = router.to_fusion_openai(dict(VENDOR, max_completion_tokens=value), "minimax", self.config)
            self.assertEqual(body.get("max_tokens"), value)

    def test_openrouter_reasoning_and_default_off_cap_low(self):
        cases = [({"enabled": False}, False, None), ({"effort": "none"}, False, None),
                 ({"enabled": True}, True, None), ({"max_tokens": 2048}, True, "low"),
                 ({"max_tokens": 2049}, True, "medium"), ({"max_tokens": 16385}, True, "high")]
        cases.extend(({"effort": level}, True, level) for level in ("low", "medium", "high", "max"))
        for family in FAMILIES.values():
            for reasoning, enabled, effort in cases:
                with self.subTest(family=family, reasoning=reasoning):
                    raw = {"reasoning": reasoning, "max_tokens": 64}
                    asked = router.caller_asked_thinking(raw)
                    self.assertIs(asked, enabled)
                    body = router.to_fusion_openai(raw, family, self.config)
                    self.assertNotIn("reasoning", body)
                    self.assertEqual(body.get("reasoning_effort"), effort)
                    self.assertIs(body.get("chat_template_kwargs", {}).get("enable_thinking", True), enabled)
                    router.apply_thinking_policy(body, "default-off-cap-low", asked_thinking=asked)
                    self.assertEqual(body.get("reasoning_effort"), "low" if enabled else None)
            raw = {"reasoning_effort": "medium", "reasoning": {"effort": "high"}}
            self.assertEqual(router.to_fusion_openai(raw, family, self.config)["reasoning_effort"], "medium")

    def test_openai_preserves_existing_reasoning_and_tool_history(self):
        for existing in (None, "", "original"):
            history = deepcopy(OPENAI_HISTORY)
            if existing is not None:
                history[1]["reasoning_content"] = existing
            expected = deepcopy(history)
            expected[1].pop("reasoning_details")
            expected[1]["reasoning_content"] = existing or "look up"
            body = router.to_fusion_openai({"messages": history}, "minimax", self.config)
            self.assertEqual(body["messages"], expected)
            self.assertIn("reasoning_details", history[1])

    def test_anthropic_removes_only_opaque_assistant_blocks(self):
        history = deepcopy(ANTHROPIC_HISTORY)
        history.append({"role": "assistant", "content": [REDACTED]})
        expected = deepcopy(history)
        expected[1]["content"].remove(REDACTED)
        expected[-1]["content"] = [{"type": "text", "text": ""}]
        body = router.to_fusion_anthropic({"messages": history}, "kimi", self.config)
        self.assertEqual(body["messages"], expected)
        self.assertIn(REDACTED, history[1]["content"])

    def test_anthropic_count_tokens_locally_and_via_bridge(self):
        path = "/v1/messages/count_tokens"
        for requested in DISPLAY.values():
            with patch.object(router, "over1m_tokenizer", return_value=object()), \
                    patch.object(router, "_prompt_counter", return_value=Mock(return_value=10)) as counter, \
                    patch.object(router, "connect") as connect:
                status, raw = self.request(path, {"model": requested, "messages": [USER]}, anthropic=True)
                self.assertEqual((status, json.loads(raw)["input_tokens"]), (200, 10))
                body = {"model": requested, "messages": ANTHROPIC_HISTORY}
                status, raw = self.request(path, body, anthropic=True)
                self.assertEqual((status, json.loads(raw)["input_tokens"]), (200, 10))
                messages = counter.return_value.call_args.args[0]
                self.assertEqual(messages[1]["reasoning_content"], "look up")
                self.assertEqual(messages[1]["tool_calls"][0]["id"], messages[2]["tool_call_id"])
                connect.assert_not_called()
            conn = Mock()
            resp = conn.getresponse.return_value
            resp.status = 200
            resp.getheader = {"Content-Type": "application/json"}.get
            resp.read.return_value = b'{"input_tokens": 24}'
            with patch.object(router, "over1m_tokenizer", return_value=None), \
                    patch.object(router, "connect", return_value=(conn, path)) as connect:
                status, raw = self.request(path, body, anthropic=True)
                self.assertEqual((status, json.loads(raw)["input_tokens"]), (200, 24))
                self.assertEqual(connect.call_args.args[:2], (self.peer.anthropic, "/messages/count_tokens"))
                sent = json.loads(conn.request.call_args.kwargs["body"])
                self.assertNotIn(REDACTED, sent["messages"][1]["content"])

    def test_primary_failover_through_real_handler_and_relay(self):
        primary = {"base_url": "http://primary.test/v1", "anthropic_base_url": "http://primary.test/anthropic"}
        self.config.has_primary = True
        for name in FAMILIES:
            self.config.lookup(name)[1]["primary"] = primary
            for anthropic in (False, True):
                for failed in (429, 502, 503, ConnectionRefusedError()):
                    with self.subTest(model=name, anthropic=anthropic, failed=failed):
                        self.check_failover(name, anthropic, failed, primary)

    def check_failover(self, name, anthropic, failed, primary):
        requested = name if failed == 429 else DISPLAY[name]
        path = "/messages" if anthropic else "/chat/completions"
        history = ANTHROPIC_HISTORY if anthropic else OPENAI_HISTORY
        stream = failed == 502
        body = {"model": requested, "messages": [USER] if failed == 429 else history,
                "stream": stream, **VENDOR}
        if stream and not anthropic:
            body["reasoning"] = {"effort": "high"}
            body["stream_options"] = {"include_usage": True}
        external = Mock()
        if isinstance(failed, OSError):
            first = failed
        else:
            external.getresponse.return_value.status = failed
            first = (external, path)
        fusion = fusion_connection(anthropic, stream)
        with patch.object(router, "connect", side_effect=[first, (fusion, path)]) as connect:
            status, raw = self.request("/v1" + path, body, anthropic=anthropic)
        self.assertEqual(status, 200)
        source = primary["anthropic_base_url" if anthropic else "base_url"]
        target = self.peer.anthropic if anthropic else self.peer.openai
        self.assertEqual([c.args[:2] for c in connect.call_args_list], [(source, path), (target, path)])
        if not isinstance(failed, OSError):
            self.assertEqual(json.loads(external.request.call_args.kwargs["body"]), body)
        sent = json.loads(fusion.request.call_args.kwargs["body"])
        self.assertEqual(sent["model"], self.config.fusion_model)
        self.assertEqual(sent["metadata"]["served_as"], requested)
        self.assertTrue(VENDOR.keys().isdisjoint(sent))
        if stream and not anthropic:
            self.assertNotIn("reasoning", sent)
            self.assertEqual(sent["reasoning_effort"], "low")
        if failed != 429:
            assistant = sent["messages"][1]
            if anthropic:
                self.assertNotIn(REDACTED, assistant["content"])
                self.assertEqual(assistant["content"][-1]["type"], "tool_use")
            else:
                self.assertEqual(assistant["reasoning_content"], "look up")
                self.assertNotIn("reasoning_details", assistant)
                self.assertEqual(assistant["tool_calls"], history[1]["tool_calls"])
        if stream:
            frames = [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
            if anthropic:
                self.assertEqual(json.loads(frames[-1])["type"], "message_stop")
                result = json.loads(frames[0])["message"]
            else:
                self.assertEqual(frames[-1], b"[DONE]")
                self.assertEqual(json.loads(frames[0])["model"], requested)
                result = json.loads(frames[-2])
        else:
            result = json.loads(raw)
        self.assertEqual(result["model"], requested)
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 32)
        if anthropic:
            self.assertEqual(result["usage"]["cache_read_input_tokens"], 32)
        if name == KIMI:
            self.assertEqual(result["usage"]["cached_tokens"], 32)


if __name__ == "__main__":
    unittest.main()
