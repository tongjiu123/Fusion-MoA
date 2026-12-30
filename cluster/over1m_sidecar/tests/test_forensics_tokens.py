"""Offline regression cases for the Dec 20 token and planning failures."""
import json
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import universal_common, virtual_context
from ..classifier import estimate_tokens
from ..config import Config, Over1MRescueError
from ..strategy_router import plan_universal
from .test_universal_engine import request, reply
from ..token_count import count_prompt, count_text, local_tokenizer
from ..universal_common import intermediate_options
from ..universal_mapreduce import UniversalMapReduceExecutor, worker_messages
from ..universal_rlm import UniversalRLMExecutor
from ..virtual_context import VirtualContext


class _Dense:
    """A one-token-per-character stand-in to force splits even on printable ASCII."""
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return range(len(text))


class TokenRegression(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name, "tokenizer.json"))
        Path(tmp.name, "chat_template.jinja").write_text(
            "{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}assistant:")
        for p in (patch.dict(os.environ, OVER1M_TOKENIZER_PATH=self.path),
                  patch.object(universal_common, "local_tokenizer", return_value=_Dense()),
                  patch.object(virtual_context, "local_tokenizer", return_value=_Dense())):
            p.start()
            self.addCleanup(p.stop)

    @unittest.skipUnless(find_spec("jinja2"), "requires Jinja2 for chat template rendering")
    def test_tool_history_on_jinja_without_items_filter(self):
        from jinja2.defaults import DEFAULT_FILTERS
        template = ("{% for k,v in messages[1].tool_calls[0].function.arguments | items %}"
                    "{{ k }}={{ v }}{% endfor %}")
        Path(self.path).with_name("chat_template.jinja").write_text(template)
        messages = [dict(role="user", content="find"),
                    dict(role="assistant", content="", tool_calls=[dict(
                        type="function", id="a", function=dict(name="search_context",
                                                              arguments='{"query":"abc"}'))]),
                    dict(role="tool", tool_call_id="a", content="result")]
        with patch.dict(DEFAULT_FILTERS):
            DEFAULT_FILTERS.pop("items", None)
            self.assertEqual(count_prompt(messages, {}, _Dense(), self.path), len("query=abc"))

    def test_control_characters(self):
        dense = "".join(map(chr, range(32))) + "\x7f9字"
        self.assertEqual(estimate_tokens(dense), len(dense))
        self.assertEqual(estimate_tokens(dense + "a" * 16), len(dense) + 5)

    @unittest.skipUnless(find_spec("jinja2"), "requires Jinja2 for chat template rendering")
    def test_native_defers_but_fixed_prompt_must_be_verifiable(self):
        huge = "x" * 8_000_001
        named = request("data")
        named["messages"][0]["name"] = huge  # serialized size alone trips native guard
        for body in (named, request(huge), request("<|im_end|>" + "a" * 17000),
                     request("data", "what is <|im_start|>?")):
            strategy, ctx, _ = plan_universal(body, Config())
            self.assertEqual(strategy, "universal_rlm")
            self.assertIsInstance(ctx, VirtualContext)
        with patch.object(universal_common, "count_prompt", return_value=None), \
                self.assertRaisesRegex(Over1MRescueError, "fixed prompt"):
            plan_universal(request("data"), Config())

    @unittest.skipUnless(find_spec("jinja2"), "requires Jinja2 for chat template rendering")
    def test_shrink_rendered_and_raw_with_absolute_overlap(self):
        body = request(("abcdefghij" * 70 + "\n") * 45, "Summarize.")
        ctx = VirtualContext(body["messages"])
        executor = UniversalMapReduceExecutor(None, target_max_tokens=10000,
                                               shard_tokens=5500, overlap_tokens=100)
        shards = executor.build_shards(ctx, body, time.monotonic() + 10)
        prev = 0
        for shard in shards:
            start, end = shard.char_range
            if prev:
                self.assertLess(start, prev)
            self.assertGreater(end, prev)
            self.assertEqual(shard.text, ctx.text[start:end])
            self.assertEqual(shard.line_range, ctx.line_range(start, end))
            self.assertLessEqual(len(shard.text), 5500)
            n = count_prompt(worker_messages(shard, ctx), intermediate_options(body), _Dense(), self.path)
            self.assertLess(n + 4096 + 1024, 10000)
            prev = end
        self.assertEqual(prev, len(ctx.text))

    @unittest.skipUnless(find_spec("jinja2"), "requires Jinja2 for chat template rendering")
    def test_subreader_split_and_one_truncation(self):
        body = request("a" * 26000)
        ctx = VirtualContext(body["messages"])
        seen = []

        def call(messages, **options):
            count = count_prompt(messages, options, _Dense(), self.path)
            seen.append((options["max_tokens"], count))
            result = reply("complete")
            if " range=11.." in messages[-1]["content"]:
                result = reply("incomplete draft")
                result["choices"][0]["finish_reason"] = "length"
            return result

        raw, usages = UniversalRLMExecutor(call, target_max_tokens=12000).execute(
            ctx, "sub_llm_batch", {"tasks": [dict(char_start=11, char_end=25000, question="Read.")]},
            time.monotonic() + 10, body)
        rows = json.loads(raw)
        self.assertEqual(len(rows), len(usages))
        self.assertGreater(len(rows), 1)
        self.assertTrue(rows[0]["truncated"])
        self.assertNotIn("incomplete draft", raw)
        self.assertEqual(rows[-1]["answer"], "complete")
        self.assertEqual(rows[-1]["char_end"], 25000)
        self.assertTrue(all(cap == 2048 and n + cap + 1024 < 12000 for cap, n in seen))


class NulRegression(unittest.TestCase):
    def test_nul_map_with_installed_tokenizer(self):
        # Run with OVER1M_TOKENIZER_PATH to exercise the exact production model.
        # Offline machines without the model still exercise the same corpus.
        doc = ("\x00" * 14 + "\x01\x02\x03\n" + "Ab!<|xy") * 70000
        self.assertEqual(doc.count("\x00") * 100, len(doc) * 56)
        self.assertEqual(sum(ord(c) < 32 for c in doc) * 100, len(doc) * 72)
        body = json.loads(json.dumps(request(doc, "Summarize this document.")))
        ctx = VirtualContext(body["messages"])
        executor = UniversalMapReduceExecutor(None)
        shards = executor.build_shards(ctx, body, time.monotonic() + 120)
        self.assertGreaterEqual(len(shards), 3)
        path = os.environ.get("OVER1M_TOKENIZER_PATH")
        if path:
            tokenizer = local_tokenizer(path)
            self.assertGreater(count_text(doc, tokenizer), 1_250_000)
            for shard in shards:
                self.assertLessEqual(count_text(shard.text, tokenizer), 600000)
                n = count_prompt(worker_messages(shard, ctx), intermediate_options(body),
                                 tokenizer, path, allow_literals=True)
                self.assertLess(n + 4096 + 1024, 850000)
        else:
            self.assertTrue(all(len(shard.text) + 16000 < 850000 for shard in shards))


if __name__ == "__main__":
    unittest.main()
