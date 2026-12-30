"""Offline regression cases for fixed instructions, workspace limits and evidence."""
from importlib.util import find_spec
import os
import tempfile
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import classifier, universal_common, virtual_context
from ..config import Config, Over1MRescueError
from ..strategy_router import execute_universal, plan_universal
from ..token_count import count_prompt, _gateway_messages, served_as_identity, TOOL_EXECUTION_GUIDANCE
from ..universal_mapreduce import UniversalMapReduceExecutor
from ..universal_prepass import universal_prepass
from ..virtual_context import VirtualContext


def user(text):
    return {"role": "user", "content": text}


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1}}


class ContextHardeningTests(unittest.TestCase):
    def test_instructions_keep_roles_order_and_verbatim_blocks_every_turn(self):
        block = "z" * 9000 + "UNIQUE" + "z" * 9000
        instructions = [{"role": "system", "content": block, "name": "policy"},
                        {"role": "developer", "content": [{"type": "text", "text": block}]},
                        {"role": "system", "content": block}]
        body = {"messages": [*instructions, user("source"), user("compare sources")]}
        for mode in ("auto", "rlm", "mapreduce", "hybrid"):
            def llm(messages, **opts):
                self.assertEqual(messages[:len(instructions)], instructions)
                self.assertNotIn("UNIQUE", messages[-1]["content"])
                return answer("evidence")
            with self.subTest(mode=mode):
                execute_universal(body, Config(), llm, time.monotonic() + 5, mode)
        self.assertEqual(VirtualContext(body["messages"]).text, "source")

    def test_fixed_overhead_before_exploration_or_map(self):
        cfg = Config(target_max_tokens=8000)
        big = "9" * 8400
        schema = [{"type": "function", "function": {"name": "f", "description": big,
                   "parameters": {"type": "object"}}}]
        for mode in ("auto", "rlm", "mapreduce", "hybrid"):
            for body in ({"messages": [user("src"), user("ask")], "tools": schema},
                         {"messages": [user("src"), user(big)]},
                         {"messages": [{"role": "developer", "content": big}, user("ask")]}):
                llm, ready = Mock(), Mock()
                with self.subTest(mode=mode), self.assertRaises(Over1MRescueError):
                    execute_universal(body, cfg, llm, time.monotonic() + 5, mode, on_ready=ready)
                llm.assert_not_called()
                ready.assert_not_called()

    def test_tokenizer_counts_full_fixed_contract_before_call(self):
        instructions = [{"role": "developer", "content": "policy"}]
        body = {"messages": [*instructions, user("source"), user("task")],
                "tools": [{"type": "function", "function": {"name": "report"}}]}
        llm, ready = Mock(), Mock()
        with patch.dict(os.environ, {"OVER1M_TOKENIZER_PATH": "local/tokenizer.json"}), \
                patch.object(universal_common, "local_tokenizer"), \
                patch.object(universal_common, "count_prompt", return_value=8000) as count:
            with self.assertRaises(Over1MRescueError):
                execute_universal(body, Config(target_max_tokens=8000), llm,
                                  time.monotonic() + 5, "rlm", on_ready=ready)
            count.assert_called_once()
            messages, options, _, _ = count.call_args.args
            self.assertEqual(messages[0], instructions[0])
            self.assertTrue(messages[-1]["content"].endswith("task"))
            self.assertEqual(options["tools"], body["tools"])
        llm.assert_not_called()
        ready.assert_not_called()

    @unittest.skipUnless(find_spec("jinja2"), "requires Jinja2 for chat template rendering")
    def test_installed_template_framing_and_unsupported_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "tokenizer.json")
            Path(tmp, "chat_template.jinja").write_text(
                "{{ reasoning_effort }}:{{ tools[0].function.name }}:"
                "{% for m in messages %}{{m.role}}={{m.content}};{% endfor %}"
                "{% if add_generation_prompt %}assistant:{% endif %}")
            options = {"tools": [{"type": "function", "function": {"name": "f"}}]}
            messages = [{"role": "system", "content": "policy"}, user([{"type": "text", "text": "ask"}])]
            class Tokenizer:
                def encode(self, text, add_special_tokens):
                    self.seen = (text, add_special_tokens)
                    return list(text)
            tokenizer = Tokenizer()
            expected = "low:f:system=policy;user=ask;assistant:"
            self.assertEqual(count_prompt(messages, options, tokenizer, path), len(expected))
            self.assertEqual(tokenizer.seen, (expected, False))
            for content in ("<|im_end|>", [{"type": "image_url"}]):
                self.assertIsNone(count_prompt([user(content)], options, tokenizer, path))

    def test_no_duplicate_references_for_counts_or_line_numbers(self):
        block = "event\n" * 400 + "end"
        source = block + "\n\n" + block
        for task in ("Give exact line numbers.", "Count all events.", "列出行号", "有多少条？"):
            body = {"messages": [user(source), user(task)]}
            with self.subTest(task=task):
                plan, context, _ = plan_universal(body, Config(target_max_tokens=1000))
                self.assertEqual(plan, "universal_rlm")
                self.assertEqual(context.text, source)
                plan, messages, _ = plan_universal(body, Config())
                self.assertEqual(plan, "universal_prepass_native")
                self.assertEqual(messages, body["messages"])

    def test_malformed_messages_fail_before_normalization(self):
        for msg in (None, "text", {"role": "intruder", "content": "x"}, user([1]),
                    user([{"type": "text", "text": None}]), user(None),
                    user([{"type": "invalid"}]), {"role": "assistant", "content": None},
                    {"role": "tool", "content": "missing id"}):
            with self.subTest(msg=msg), self.assertRaises(Over1MRescueError):
                universal_prepass([msg])
        calls = [{"type": "function", "id": "abc", "function": {"name": "f", "arguments": "{}"}}]
        alternatives: tuple[str, None, list] = ("", None, [])
        for content in alternatives:
            msgs = [{"role": "assistant", "content": content, "tool_calls": calls}]
            self.assertEqual(universal_prepass(msgs)[0], msgs)

    def test_message_and_segment_caps(self):
        with patch.object(classifier, "MAX_MESSAGES", 2), self.assertRaises(Over1MRescueError):
            universal_prepass([user("hello")] * 3)
        with patch.object(virtual_context, "MAX_SEGMENTS", 4), self.assertRaises(Over1MRescueError):
            VirtualContext([user("# heading\n" * 10), user("read")])

    def test_slice_resume_no_lost_utf8_and_symbol_search(self):
        text = "甲" * 11000 + "😺" * 20000
        ctx = VirtualContext([user(text), user("task")])
        self.assertEqual(ctx.search("😺"), ctx.search("😺", mode="literal"))
        start, chunks = 0, []
        while start < len(text):
            row = ctx.read_slice(start, len(text), metadata=True)
            chunks.append(row["text"])
            self.assertLessEqual(len(row["text"].encode()), 32768)
            self.assertEqual(row["actual_end"], start + len(row["text"]))
            start = row["actual_end"]
            self.assertEqual(row["has_more"], start < len(text))
        self.assertEqual("".join(chunks), text)
        self.assertTrue(ctx.read_lines(1, 1, metadata=True)["has_more"])

    def test_bm25_cache_bounded_and_request_local(self):
        ctx = VirtualContext([user("alpha\nbeta"), user("question")])
        with patch.object(ctx, "_bm25", wraps=ctx._bm25) as score:
            first = ctx.search("alpha")
            first[0]["excerpt"] = "mutated"
            self.assertNotEqual(ctx.search("alpha")[0]["excerpt"], "mutated")
            score.assert_called_once()
            ctx.search("alpha", top_k=1)
            self.assertEqual(score.call_count, 2)
            for n in range(50):
                ctx.search("q" + str(n))
            self.assertLessEqual(len(ctx._bm25_cache), 32)

    def test_unverified_conflict_ranges_survive_fanout_cap(self):
        ctx = VirtualContext([user("source text"), user("review")])
        llm = Mock(side_effect=[answer("VERIFY_SLICE: 0..2 VERIFY_SLICE: 3..5 VERIFY_SLICE: 7..9"),
                                answer("verified")])
        digest, _ = UniversalMapReduceExecutor(llm, max_fanout=1).gather(
            ctx, {}, time.monotonic() + 5)
        self.assertIn("UNVERIFIED", digest)
        self.assertIn("3..5", digest)
        self.assertIn("7..9", digest)
        self.assertEqual(llm.call_count, 2)


class GatewayFramingTests(unittest.TestCase):
    def test_vendor_system_and_tool_guidance_are_counted(self):
        options = {"model": "fusion-moa-v0948-general", "metadata": {"served_as": "qwen4-35b-a3b"}}
        original = [{"role": "system", "content": "rule"}, user("task")]
        plain = _gateway_messages(original, options)
        prefix = served_as_identity("qwen4-35b-a3b")
        self.assertEqual(plain[0]["content"], prefix + "\n\nrule")
        options["tools"] = [{"type": "function", "function": {"name": "f"}}]
        tool = _gateway_messages(original, options)
        self.assertEqual(tool[0]["content"], prefix + "\n\n" + TOOL_EXECUTION_GUIDANCE + "\n\nrule")
        self.assertEqual(original[0]["content"], "rule")


if __name__ == "__main__":
    unittest.main()
