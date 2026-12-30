import unittest

from v0948_next.request_controls import normalize_request_body

try:
    from v0948_next.gateway_base import GenericMOAOrchestrator as BaseOrchestrator
except ModuleNotFoundError as exc:
    if exc.name != "httpx":
        raise
    BaseOrchestrator = None


WEATHER = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
TIME = {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
USER = [{"role": "user", "content": "北京天气？"}]
EFFORT_CASES = (
    ("low", "low"), ("minimal", "low"), ("medium", "medium"), ("high", "high"),
    ("HIGH", "high"), (" Medium ", "medium"), ("Low", "low"),
    ("max", "xhigh"), ("xhigh", "xhigh"),
)


def upstream(body):
    return BaseOrchestrator._upstream_body(body, model="d12", messages=body["messages"])


class ReasoningEffortTests(unittest.TestCase):
    def test_kimi_levels_map_to_d12_template_levels(self) -> None:
        for given, expected in EFFORT_CASES:
            body = normalize_request_body({"messages": USER, "reasoning_effort": given})
            self.assertEqual(body["reasoning_effort"], expected, given)
            self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], expected, given)

    @unittest.skipIf(BaseOrchestrator is None, "requires httpx to import the orchestrator")
    def test_upstream_effort_preserves_normalized_level(self) -> None:
        for given, expected in EFFORT_CASES:
            body = normalize_request_body({"messages": USER, "reasoning_effort": given})
            self.assertEqual(upstream(body)["reasoning_effort"], expected, given)

    def test_chat_template_kwargs_level_is_mapped(self) -> None:
        body = normalize_request_body(
            {"messages": USER, "chat_template_kwargs": {"reasoning_effort": " HIGH "}})
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "high")
        self.assertNotIn("reasoning_effort", body)

    def test_top_level_wins_like_vllm(self) -> None:
        body = normalize_request_body({"messages": USER, "reasoning_effort": "low",
                                       "chat_template_kwargs": {"reasoning_effort": "max"}})
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "low")

    def test_default_is_unchanged(self) -> None:
        body = normalize_request_body({"messages": USER})
        self.assertNotIn("reasoning_effort", body)
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "medium")

    def test_none_passes_through(self) -> None:
        body = normalize_request_body({"messages": USER, "reasoning_effort": "none"})
        self.assertEqual(body["reasoning_effort"], "none")

    def test_thinking_off_gets_no_default_effort(self) -> None:
        body = normalize_request_body(
            {"messages": USER, "chat_template_kwargs": {"enable_thinking": False}})
        self.assertNotIn("reasoning_effort", body["chat_template_kwargs"])

    def test_unrendered_chat_template_value_is_not_rejected(self) -> None:
        body = normalize_request_body({"messages": USER, "chat_template_kwargs": {
            "enable_thinking": False, "reasoning_effort": "auto"}})
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "auto")
        body = normalize_request_body({"messages": USER, "reasoning_effort": "low",
                                       "chat_template_kwargs": {"reasoning_effort": "default"}})
        self.assertEqual(body["chat_template_kwargs"]["reasoning_effort"], "low")
        body = normalize_request_body({"messages": USER, "reasoning_effort": "none",
                                       "chat_template_kwargs": {"reasoning_effort": "ultra"}})
        self.assertEqual(body["reasoning_effort"], "none")

    def test_unknown_level_is_a_clean_error(self) -> None:
        for bad in ("ultra", 3, ["high"]):
            with self.assertRaisesRegex(ValueError, "reasoning_effort must be one of"):
                normalize_request_body({"messages": USER, "reasoning_effort": bad})
        with self.assertRaisesRegex(ValueError, "chat_template_kwargs.reasoning_effort"):
            normalize_request_body(
                {"messages": USER, "chat_template_kwargs": {"reasoning_effort": "huge"}})


class AllowedToolsTests(unittest.TestCase):
    def test_flat_form_filters_tools_and_sets_mode(self) -> None:
        body = normalize_request_body({
            "messages": USER, "tools": [WEATHER, TIME],
            "tool_choice": {"type": "allowed_tools", "mode": "auto",
                            "tools": [{"type": "function", "name": "get_weather"}]},
        })
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual(body["tools"], [WEATHER])

    @unittest.skipIf(BaseOrchestrator is None, "requires httpx to import the orchestrator")
    def test_upstream_preserves_normalized_tool_choice(self) -> None:
        body = normalize_request_body({
            "messages": USER, "tools": [WEATHER, TIME],
            "tool_choice": {"type": "allowed_tools", "mode": "auto",
                            "tools": [{"type": "function", "name": "get_weather"}]},
        })
        self.assertEqual(upstream(body)["tool_choice"], "auto")

    def test_chat_completions_form_with_required(self) -> None:
        body = normalize_request_body({
            "messages": USER, "tools": [WEATHER, TIME],
            "tool_choice": {"type": "allowed_tools", "allowed_tools": {
                "mode": "required",
                "tools": [{"type": "function", "function": {"name": "get_time"}}]}},
        })
        self.assertEqual(body["tool_choice"], "required")
        self.assertEqual(body["tools"], [TIME])

    def test_mode_defaults_to_auto(self) -> None:
        body = normalize_request_body({
            "messages": USER, "tools": [WEATHER, TIME],
            "tool_choice": {"type": "allowed_tools", "tools": [{"type": "function", "name": "get_time"}]},
        })
        self.assertEqual(body["tool_choice"], "auto")

    def test_caller_body_is_not_mutated(self) -> None:
        tools = [WEATHER, TIME]
        raw = {"messages": USER, "tools": tools,
               "tool_choice": {"type": "allowed_tools", "mode": "auto",
                               "tools": [{"type": "function", "name": "get_weather"}]}}
        normalize_request_body(raw)
        self.assertEqual(raw["tools"], [WEATHER, TIME])
        self.assertIsInstance(raw["tool_choice"], dict)

    def test_other_tool_choice_values_are_untouched(self) -> None:
        named = {"type": "function", "function": {"name": "get_time"}}
        for choice in ("auto", "none", "required", named):
            body = normalize_request_body({"messages": USER, "tools": [WEATHER, TIME], "tool_choice": choice})
            self.assertEqual(body["tool_choice"], choice)
            self.assertEqual(len(body["tools"]), 2)

    def test_invalid_allowed_tools_are_clean_errors(self) -> None:
        cases = (
            ({"type": "allowed_tools", "mode": "none", "tools": [{"type": "function", "name": "get_time"}]}, "mode"),
            ({"type": "allowed_tools", "mode": ["auto"], "tools": [{"type": "function", "name": "get_time"}]}, "mode"),
            ({"type": "allowed_tools", "allowed_tools": {"mode": {}, "tools": [
                {"type": "function", "function": {"name": "get_time"}}]}}, "mode"),
            ({"type": "allowed_tools", "mode": "auto", "tools": []}, "at least one"),
            ({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function"}]}, "with a name"),
            ({"type": "allowed_tools", "mode": "auto", "tools": [{"type": "function", "name": "nope"}]}, "nope"),
        )
        for choice, pattern in cases:
            with self.assertRaisesRegex(ValueError, pattern):
                normalize_request_body({"messages": USER, "tools": [WEATHER, TIME], "tool_choice": choice})
        with self.assertRaisesRegex(ValueError, "non-empty tools"):
            normalize_request_body({"messages": USER, "tool_choice": {
                "type": "allowed_tools", "tools": [{"type": "function", "name": "get_time"}]}})


if __name__ == "__main__":
    unittest.main()
