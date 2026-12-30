"""Offline fault injection for workspace progress, coverage and budgets."""
import ast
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
from ..sandbox import SafePythonSandbox
from .test_universal_engine import reply, request
from ..universal_rlm import UniversalRLMExecutor
from ..virtual_context import VirtualContext


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.body = request("alpha\nbeta\n", "Find beta.")
        self.ctx = VirtualContext(self.body["messages"])
        self.deadline = time.monotonic() + 5

    def test_duplicate_outline_is_not_executed_and_hints_are_private(self):
        llm = Mock(side_effect=[
            reply(tool="get_outline", offset=0, limit=1),
            reply(tool="get_outline", limit=1, offset=0),
            reply(tool="read_slice", start_line=2, end_line=2),
            reply("Found beta."), reply("beta")])
        with patch.object(self.ctx, "get_outline", wraps=self.ctx.get_outline) as outline:
            UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        outline.assert_called_once()
        self.assertIn("different segment", llm.call_args_list[2].args[0][-1]["content"])
        evidence = llm.call_args.args[0][-1]["content"]
        self.assertIn("beta", evidence)
        self.assertNotIn("different segment", evidence)
        self.assertNotIn("Tool rejected", evidence)

    def test_repeated_outline_stops_after_two_non_progress_turns(self):
        llm = Mock(return_value=reply(tool="get_outline"))
        with self.assertRaisesRegex(Over1MRescueError, "progress"):
            UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        self.assertEqual(llm.call_count, 3)

    def test_empty_searches_and_unchanged_results_do_not_count_as_progress(self):
        llm = Mock(side_effect=[reply(tool="search_context", query="missing", mode="literal", top_k=n)
                                for n in range(1, 7)])
        with self.assertRaisesRegex(Over1MRescueError, "progress"):
            UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        self.assertEqual(llm.call_count, 2)
        llm = Mock(side_effect=[*[reply(tool="search_context", query="beta", mode="literal", top_k=n)
                                  for n in range(1, 4)], reply("beta")])
        UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        self.assertEqual(llm.call_count, 4)
        self.assertNotIn("tools", llm.call_args.kwargs)
        self.assertEqual(llm.call_args.args[0][-1]["content"].count("[search_context]"), 1)

    def test_search_then_rejected_slice_and_duplicate_pivots_to_evidence(self):
        search = reply(tool="search_context", query="beta")
        llm = Mock(side_effect=[search, reply(tool="read_slice", seg_id="bad-id"), search, reply("beta")])
        UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        digest = llm.call_args.args[0][-1]["content"]
        self.assertIn("beta", digest.split("[CURRENT_TASK]")[0])
        self.assertNotIn("Tool rejected", digest)
        self.assertNotIn("Duplicate tool", digest)

    def test_slice_accepts_only_consistent_redundant_segment(self):
        executor = UniversalRLMExecutor(None)
        ctx = VirtualContext(request("a" * 18000)["messages"])
        args = dict(seg_id=ctx.segments[0].seg_id, char_start=3, char_end=7)
        self.assertEqual(executor.execute(ctx, "read_slice", args, self.deadline)[0], "aaaa")
        with self.assertRaises(ValueError):
            executor.execute(ctx, "read_slice", dict(args, char_end=17000), self.deadline)

    def test_rejected_call_is_never_used_as_evidence(self):
        llm = Mock(side_effect=[reply(tool="read_slice", seg_id="bad-id"),
                                reply(tool="read_slice", char_start=6, char_end=10),
                                reply("Ready"), reply("beta")])
        UniversalRLMExecutor(llm).run(self.ctx, self.body, self.deadline)
        self.assertIn("Tool rejected", llm.call_args_list[1].args[0][-1]["content"])
        digest = llm.call_args.args[0][-1]["content"]
        self.assertNotIn("Tool rejected", digest)
        self.assertNotIn("bad-id", digest)
        self.assertIn("[read_slice]\nbeta", digest)

    def test_same_text_at_distinct_positions_counts_as_separate_evidence(self):
        body = request("alpha\n" * 3)
        llm = Mock(side_effect=[
            *(reply(tool="read_slice", start_line=i, end_line=i) for i in (1, 2, 3)),
            reply("Three occurrences."), reply("3")])
        UniversalRLMExecutor(llm).run(VirtualContext(body["messages"]), body, self.deadline)
        self.assertEqual(llm.call_args.args[0][-1]["content"].count("[read_slice]\nalpha"), 3)

    def test_readers_inherit_long_instructions_and_reserve_a_margin(self):
        privileged = [{"role": "developer", "content": "a" * 18001},
                      {"role": "system", "content": "preserve priority"}]
        self.body["messages"][:0] = privileged
        ctx = VirtualContext(self.body["messages"])
        task = dict(char_start=0, char_end=5, question="Which value?")
        llm = Mock(return_value=reply("alpha"))
        UniversalRLMExecutor(llm).execute(ctx, "sub_llm_batch", {"tasks": [task]}, self.deadline)
        self.assertEqual(llm.call_args.args[0][:2], privileged)
        llm.reset_mock()
        # About 5,800 input tokens plus 1,024 output. A 7,000 budget must not dispatch.
        with self.assertRaises(Over1MRescueError):
            UniversalRLMExecutor(llm, max_sub_tokens=7000).execute(
                ctx, "sub_llm_batch", {"tasks": [task]}, self.deadline)
        llm.assert_not_called()

    def test_field_summary_counts_values_too_long_to_include(self):
        body = request("x=3 x=" + "a" * 129 + "\nx=" + "字" * 128 + " x=" + "字" * 130)
        box = SafePythonSandbox(vctx=VirtualContext(body["messages"]))
        summary = ast.literal_eval(box.run("field_summary('x')"))
        self.assertEqual(summary["skipped_long_values"], 2)
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["counts"], {"3": 1, "字" * 128: 1})

    def test_capped_multibyte_tool_result_has_resume_offset(self):
        ctx = VirtualContext(request("字" * 16000)["messages"])
        output, _ = UniversalRLMExecutor(None).execute(
            ctx, "read_slice", dict(char_start=7, char_end=16000), self.deadline)
        self.assertLessEqual(len(output.encode()), 32 * 1024)
        row = json.loads(output)
        self.assertTrue(row["has_more"])
        self.assertEqual(row["actual_end"], len(row["text"]) + 7)
        self.assertEqual(ctx.text[7:row["actual_end"]], row["text"])


if __name__ == "__main__":
    unittest.main()
