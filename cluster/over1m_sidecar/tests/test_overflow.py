"""Tier 3 safeguards on synthetic conversational and citation payloads."""
import json
import unittest

if not __package__:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..classifier import estimate_messages, estimate_tokens
from ..config import Over1MRescueError
from ..tier3_overflow_masking import compact_s7_citation_eval, compact_s8_agent_loop


class OverflowTests(unittest.TestCase):
    def test_json_citation_prompt_keeps_original_query_answer(self):
        payload = {
            "Query": "Original query\nwith formatting",
            "工具调用结果": [
                {"content": "source_id: case\nirrelevant detail"},
                {"content": "source_id: Case\nimportant excerpt"},
                {"content": "source_id: noise\n" + "more" * 100},
            ],
            "待评估答案": "Claim with [[Case]].",
        }
        instructions = "Evaluate 【Query】、【工具调用结果】和【待评估答案】\n"
        text = instructions + json.dumps(payload, ensure_ascii=False)
        one = dict(payload, 工具调用结果=payload["工具调用结果"][1:2])
        limit = estimate_tokens(instructions + json.dumps(one, ensure_ascii=False)) + 2
        compact = compact_s7_citation_eval(text, limit)
        self.assertTrue(compact.startswith(instructions))
        self.assertLessEqual(estimate_tokens(compact), limit)
        result = json.loads(compact[len(instructions):])
        self.assertEqual(result["Query"], payload["Query"])
        self.assertEqual(result["待评估答案"], payload["待评估答案"])
        self.assertEqual(result["工具调用结果"], payload["工具调用结果"][1:2])

    def test_heading_citation_prompt_url_priority(self):
        prefix = "【Query】exact question\n【工具调用结果】"
        suffix = "【待评估答案】see https://example.org/doc"
        match = "source_id: A https://example.org/doc"
        miss = "source_id: B missing detail here"
        text = prefix + miss + "\n\n" + match + suffix
        compact = compact_s7_citation_eval(text, estimate_tokens(prefix + match + suffix) + 1)
        self.assertEqual(compact, prefix + match + suffix)

    def test_citation_bm25_prefers_relevant_entry(self):
        prefix = "【Query】question\n【工具调用结果】"
        suffix = "【待评估答案】incremental reimbursement"
        rows = ["inconsequential word noise", "incremental reimbursement"]
        text = prefix + "\n\n".join(rows) + suffix
        self.assertIn(rows[1], compact_s7_citation_eval(text, estimate_tokens(text) - 2))

    def test_protected_content_never_silently_cut(self):
        with self.assertRaises(Over1MRescueError):
            compact_s7_citation_eval("【Query】Q【工具调用结果】1【待评估答案】A", 2)
        with self.assertRaises(Over1MRescueError):
            compact_s8_agent_loop([{"role": "user", "content": "request"}], target_tokens=1)

    def test_agent_keeps_newest_and_preserves_recent_history(self):
        messages = [
            {"role": "system", "content": "policy"},
            {"role": "user", "content": "query"},
            {"role": "tool", "tool_call_id": "one", "content": "same observation"},
            {"role": "tool", "tool_call_id": "two", "content": "头" * 4000 + "tail"},
            {"role": "tool", "tool_call_id": "three", "content": "same observation"},
            {"role": "tool", "tool_call_id": "four", "content": "recent" * 2000},
        ]
        out = compact_s8_agent_loop(messages, keep_recent=2)
        self.assertEqual(out[:2], messages[:2])
        self.assertEqual(out[-2:], messages[-2:])
        self.assertIn("message=4", out[2]["content"])
        self.assertEqual(out[2]["tool_call_id"], "one")
        self.assertIn("sha256=", out[3]["content"])
        self.assertTrue(out[3]["content"].endswith("tail"))
        self.assertLess(len(out[3]["content"].encode()), 4300)
        self.assertEqual(messages[2]["content"], "same observation")

    def test_giant_recent_dump_keeps_targeted_middle_evidence(self):
        body = "start" + " filler" * 45000 + "\nquantum payment discrepancy\n" + " filler" * 45000 + "end"
        messages = [{"role": "user", "content": [{"type": "text", "text": "payment discrepancy"}]},
                    {"role": "tool", "tool_call_id": "abc", "content": body}]
        out = compact_s8_agent_loop(messages, target_tokens=8000)
        self.assertLessEqual(estimate_messages(out), 8000)
        preview = out[1]["content"]
        self.assertTrue(preview.startswith("start"))
        self.assertTrue(preview.endswith("end"))
        self.assertIn("quantum payment discrepancy", preview)
        self.assertEqual(out[1]["tool_call_id"], "abc")
