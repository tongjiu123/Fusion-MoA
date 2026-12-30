"""No network access. Exercise the benchmark gate and per-call usage accounting."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import bench_live
from ..bench_universal_generalization import _Meter
from ..config import Config
from ..sandbox import SafePythonSandbox
from ..virtual_context import VirtualContext
from ..universal_common import intermediate, complete


class BenchmarkGateTests(unittest.TestCase):
    def test_repeated_dashboard_snapshot_cannot_admit_a_new_call(self):
        guard = bench_live._Guard("localhost", None)
        sock = Mock()
        guard.sockets[sock] = time.monotonic() + 10
        with patch.object(bench_live, "_active", side_effect=[(1, "a"), (1, "a"), (0, "b")]) as observe:
            guard.check()
            guard.sockets.clear()
            guard.check()
            self.assertEqual(observe.call_count, 3)
        self.assertFalse(guard.stop.is_set())
        with patch.object(bench_live, "_active", return_value=(1, "c")), self.assertRaises(ValueError):
            guard.check()
        self.assertTrue(guard.stop.is_set())

    def test_missing_or_queued_dashboard_rejected(self):
        with patch.object(bench_live.http.client, "HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            for raw in (b'{"ok":true,"total_active":0}', b'{"ok":true,"total_active":0,"total_queued":1}'):
                response.read.return_value = raw
                with self.assertRaises(ValueError):
                    bench_live._active("localhost")

    def test_real_counters_and_missing_counters(self):
        messages = [dict(role="system", content="worker"), dict(role="user",
                    content="[SHARD_METADATA x]\nbody\n\n[CURRENT_TASK]\nquestion")]
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 81}}
        answer = {"usage": usage, "choices": [{"message": {"content": "OK"}}]}
        meter = _Meter(Mock(return_value=answer))
        meter(messages)
        self.assertEqual(meter.stats()["map_cache_rate"], .81)
        del usage["prompt_tokens_details"]
        meter(messages)
        self.assertIsNone(meter.stats()["cached_tokens"])
        self.assertIsNone(meter.stats()["map_cache_rate"])

    def test_implicit_output_does_not_grant_io(self):
        box = SafePythonSandbox()
        self.assertEqual(box.run("n = 17\nprint(n, 2 * n)"), "(17, 34)")
        for code in ("print(1, file=2)", "print(open('x'))", "print(1)\n2", "print(1, flush=True)"):
            with self.assertRaises(ValueError):
                box.run(code)

    def test_bounded_field_statistics(self):
        ctx = VirtualContext([{"role": "user", "content": "unit=a x=1\nunit=b x=5\nunit=a x=3"}])
        box = SafePythonSandbox(vctx=ctx)
        self.assertEqual(box.run("field_summary('unit')['counts']['a']"), "2")
        self.assertEqual(box.run("a = field_summary('x',[50,90])\n(a['p50'], a['p90'], a['mean'])"), "(3, 5, 3)")
        self.assertEqual(box.run(r"len(CONTEXT.split('\n')), CONTEXT.count('unit=')"), "(3, 3)")
        for code in ("CONTEXT.split('=')", "CONTEXT.count.__class__", "field_summary('.*')",
                     "field_summary('x', [101])", "CONTEXT.splitlines()"):
            with self.assertRaises(ValueError):
                box.run(code)
        self.assertTrue(Config.from_env({"OVER1M_DISABLE_MOA": "1"}).disable_moa)
        self.assertFalse(Config.from_env({"OVER1M_DISABLE_MOA": "0"}).disable_moa)

    def test_intermediate_and_final_policy(self):
        config = Config.from_env({"OVER1M_DEADLINE_SECONDS": "300"})
        self.assertEqual(config.deadline_seconds, 300)
        with self.assertRaises(ValueError):
            Config(deadline_seconds=301)
        body = {"model": "test", "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": True}}
        client = Mock(return_value={"usage": {"prompt_tokens": 10, "completion_tokens": 1},
                                    "choices": [{"message": {"content": "ok"}}]})
        deadline = time.monotonic() + 10
        intermediate(client, [], body, deadline, 850000)
        self.assertFalse(client.call_args.kwargs["chat_template_kwargs"]["enable_thinking"])
        self.assertFalse(client.call_args.kwargs["metadata"]["moa"]["enabled"])
        complete(client, [], body, deadline, 850000)
        self.assertEqual(client.call_args.kwargs, body)
