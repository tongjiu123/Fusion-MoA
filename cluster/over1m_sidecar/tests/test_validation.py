"""Regression tests for final validation, bounded retries and protocol fidelity."""
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..config import Over1MRescueError
from ..protocol import completion, events, openai_request
from ..tier2_moa_rlm import unpack
from ..universal_common import complete
from ..validation import validate_contract, validate_final

_USAGE = {"prompt_tokens": 3, "completion_tokens": 1}
_BOOL = {"type": "object", "required": ["x"], "properties": {"x": {"type": "boolean"}},
         "additionalProperties": False}
_TOOL = {"type": "function", "function": {"name": "report", "parameters": _BOOL}}


def formatted(schema):
    return {"response_format": {"type": "json_schema", "json_schema": {
        "name": "result", "strict": True, "schema": schema}}}


def call(args, name="report", ident="a"):
    return {"type": "function", "id": ident,
            "function": {"name": name, "arguments": args}}


def result(text=None, finish="stop", calls=None):
    message = {"role": "assistant", "content": text}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": _USAGE}


class ValidationTests(unittest.TestCase):
    def run_final(self, backend, body):
        return complete(backend, [{"role": "user", "content": "Make a determination"}],
                        body, time.monotonic() + 5, 8000)

    def test_required_boolean_and_one_corrective_attempt(self):
        for bad in ("{}", '{"x":1}', '{"x":"false"}', '{"x":true,"x":true}', '{"x":true,"y":null}'):
            with self.subTest(bad=bad):
                backend = Mock(return_value=result(bad))
                with self.assertRaises(Over1MRescueError):
                    self.run_final(backend, dict(formatted(_BOOL), max_tokens=7))
                self.assertEqual(backend.call_count, 2)
                self.assertEqual([c.kwargs["max_tokens"] for c in backend.call_args_list], [7, 7])
        backend = Mock(side_effect=[result("{}"), result('{"x":false}')])
        reply = self.run_final(backend, formatted(_BOOL))
        self.assertEqual(reply["usage"]["total_tokens"], 8)
        self.assertEqual(reply["choices"][0]["message"]["content"], '{"x":false}')

    def test_truncation_precedes_parsing_and_does_not_raise_budget(self):
        with patch(__package__.rpartition(".")[0] + ".tier2_moa_rlm.parse_json", side_effect=AssertionError):
            with self.assertRaisesRegex(Over1MRescueError, "Truncated"):
                unpack(result(None, "length", [call("{")]), True)
        backend = Mock(return_value=result('{"x":true}', "length"))
        with self.assertRaisesRegex(Over1MRescueError, "Truncated"):
            self.run_final(backend, dict(formatted(_BOOL), max_completion_tokens=9))
        self.assertEqual([c.kwargs["max_completion_tokens"] for c in backend.call_args_list], [9, 9])
        self.assertFalse(any("max_tokens" in c.kwargs for c in backend.call_args_list))

    def test_nested_schema_and_unsupported_dormant_branch(self):
        schema = {"type": "array", "minItems": 1, "maxItems": 2,
                  "items": {"nullable": True, "oneOf": [
                      {"type": "number", "minimum": 0, "maximum": 2},
                      {"anyOf": [{"enum": [False, "x"]}, {"const": {"k": True}}]}]}}
        for value in ([None], [0, 2], [False, "x"], [{"k": True}]):
            validate_final({"content": json.dumps(value)}, formatted(schema), "stop")
        for bad in ([], [1, 2, 3], [True], [{"k": 1}], [3], [-1]):
            with self.subTest(bad=bad), self.assertRaises(Over1MRescueError):
                validate_final({"content": json.dumps(bad)}, formatted(schema), "stop")
        with self.assertRaises(Over1MRescueError):
            validate_final({"content": "2"}, formatted({"oneOf": [{"type": "integer"}, {"type": "number"}]}), "stop")
        backend = Mock()
        with self.assertRaises(Over1MRescueError):
            self.run_final(backend, formatted({"anyOf": [{}, {"properties": {"x": {"pattern": ".*"}}}]}))
        backend.assert_not_called()
        with self.assertRaises(Over1MRescueError):
            validate_contract(formatted({"type": "object", "required": "key"}))

    def test_every_function_and_choice(self):
        good = call('{"x":true}')
        body = dict(tools=[_TOOL], tool_choice="required")
        for bad in [call("{}", ident="b"), call('{"x":1}', ident="b"), call("[]", ident="b"),
                    call("{}", "other", "b"), call('{"x":NaN}', ident="b")]:
            with self.subTest(bad=bad), self.assertRaises(Over1MRescueError):
                self.run_final(Mock(return_value=result(calls=[good, bad])), body)
        for choice, response in [("none", result(calls=[good])), ("required", result("no tool")),
                                 (_TOOL, result("no tool")), (_TOOL, result(calls=[call("{}", "other")]))]:
            with self.subTest(choice=choice), self.assertRaises(Over1MRescueError):
                self.run_final(Mock(return_value=response), dict(body, tool_choice=choice))
        self.run_final(Mock(return_value=result(calls=[good])), dict(body, tool_choice=_TOOL))

    def test_concrete_verdicts(self):
        body = {"response_format": {"type": "json_object"}}
        for values in ({}, [None], {"a": "TBD"}, {"a": {"passed": None, "reasoning": "Some text"}}):
            with self.subTest(values=values), self.assertRaises(Over1MRescueError):
                validate_final({"content": json.dumps({"verdicts": values})}, body, "stop")
        with self.assertRaises(Over1MRescueError):
            validate_final({"content": '{"verdicts":[{"check_id":"a","reasoning":"unavailable"}]}'}, {}, "stop")
        validate_final({"content": '{"verdicts":{"a":{"passed":false}}}'}, body, "stop")

    def test_reasoning_filtered_before_validation(self):
        backend = Mock(return_value=result('<think>first\nsecond</think> {"x":true}'))
        answer = self.run_final(backend, formatted(_BOOL))
        self.assertEqual(answer["choices"][0]["message"]["content"], '{"x":true}')
        self.assertEqual(unpack(result('a<think>b</think>c'))[0]["content"], "ac")
        for text in ("<think>unfinished", "<think>alone</think>", "oops</think>"):
            with self.assertRaises(Over1MRescueError):
                unpack(result(text))


class AnthropicTests(unittest.TestCase):
    def test_tool_error_and_unsupported_blocks(self):
        for content in ("result", [{"type": "text", "text": "out"}]):
            def convert(error):
                block = dict(type="tool_result", tool_use_id="a", content=content, is_error=error)
                return openai_request({"messages": [{"role": "user", "content": [block]}]})["messages"][0]
            self.assertNotEqual(convert(False), convert(True))
            self.assertIn("is_error=true", str(convert(True)))
        for block in ({"type": "thinking"}, {"type": "document"}, {"type": "text", "text": None}):
            with self.assertRaises(Over1MRescueError):
                openai_request({"messages": [{"role": "assistant", "content": [block]}]})
        with self.assertRaises(Over1MRescueError):
            openai_request({"messages": [{"role": "unknown", "content": "hi"}]})

    def test_stop_sequence_sse_and_length_priority(self):
        response = completion("m", {"content": "answer"}, _USAGE, True, "stop", "END")
        self.assertEqual((response["stop_reason"], response["stop_sequence"]), ("stop_sequence", "END"))
        packets = [json.loads(e.split("data: ")[1]) for e in events(response, True)]
        self.assertIsNone(packets[0]["message"]["stop_sequence"])
        self.assertEqual(packets[-2]["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "END"})
        msg = {"content": None, "tool_calls": [call("{}")]}
        self.assertEqual(completion("m", msg, _USAGE, True, "length")["stop_reason"], "max_tokens")
        self.assertEqual(completion("m", msg, _USAGE, True, "tool_calls")["stop_reason"], "tool_use")


if __name__ == "__main__":
    unittest.main()
