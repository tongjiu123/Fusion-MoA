import ast
import json
import os
from pathlib import Path
import py_compile
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from cluster.router import remote_engine_prober as prober
from test_kv_pressure_upgrade import RouterConfigTestCase
from test_opt3_router_prober import DONE, HEARTBEAT, OPENAI_OUTPUT, stream_error, upstream_response
from test_router_audit_fixes import make_handler, read_wire_response


HERE = Path(__file__).resolve().parents[1]
ENGINE_ERROR = b'{"error":{"message":"EngineCore encountered an issue"}}'
KERNEL_PATH = "vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py"


@patch.multiple(router, SSE_HOLD_SECONDS=60, STREAM_HANDOFF_MAX_RETRIES=2)
class EngineErrorHandoffTests(unittest.TestCase):
    def dispatch(self, responses, *, stream, peer_count=20):
        peers = [router.Peer(f"peer-{i}", f"http://gateway-{i}.test/v1", f"http://bridge-{i}.test/v1")
                 for i in range(peer_count)]

        def peer_order(*args, reserve_weight, is_giant, **kwargs):
            peers[0].enter(reserve_weight, is_giant=is_giant)
            return peers, [0.0] * len(peers)

        config = Mock(fusion_peers=peers, peer_order=Mock(side_effect=peer_order))
        config.recall_peer.return_value = None
        handler = make_handler(config)
        handler.path = "/v1/chat/completions"
        handler.maintenance_waited = 0.0
        connections = [Mock(sock=None, getresponse=Mock(return_value=response)) for response in responses]
        with patch.object(router, "connect", side_effect=[(conn, handler.path) for conn in connections]) as connect:
            result = handler.relay_fusion("/chat/completions", {}, "model", "fusion", stream, False)
        expected_peers = peers[:len(responses)]
        self.assertEqual([attempt.args[0] for attempt in connect.call_args_list],
                         [peer.openai for peer in expected_peers])
        self.assertEqual([peer._inflight for peer in peers], [0] * peer_count)
        for conn, response in zip(connections, responses):
            conn.close.assert_called_once_with()
            self.assertTrue(response.closed)
        return result, read_wire_response(handler), handler.capture_info

    def http_500(self, content_type="application/json"):
        return upstream_response(ENGINE_ERROR, status=500, content_type=content_type)

    def test_http_500_retries_for_nonstream_and_stream_callers(self):
        for stream, body, content_type in (
            (False, b'{"id": "healthy"}', "application/json"),
            (True, OPENAI_OUTPUT + DONE, "text/event-stream"),
        ):
            with self.subTest(stream=stream):
                result, wire, capture = self.dispatch([
                    self.http_500(), upstream_response(body, content_type=content_type),
                ], stream=stream)
                self.assertEqual(result, (200, None))
                self.assertEqual(wire, (200, body))
                self.assertEqual(capture["stream_handoffs"], 1)
                self.assertEqual(capture["peers_away"], ["peer-0"])
                self.assertEqual(capture["fusion_peer"], "peer-1")

    def test_sse_500_is_retried_without_committing_the_failed_stream(self):
        result, wire, capture = self.dispatch([
            upstream_response(HEARTBEAT + stream_error(500)), upstream_response(OPENAI_OUTPUT + DONE),
        ], stream=True)
        self.assertEqual(result, (200, None))
        self.assertEqual(wire, (200, OPENAI_OUTPUT + DONE))
        self.assertEqual(capture["stream_handoffs"], 1)

    def test_repeated_http_500_caps_attempts_across_twenty_peers(self):
        result, (status, body), capture = self.dispatch([
            self.http_500(), self.http_500(), self.http_500("text/event-stream"),
        ], stream=False)
        self.assertEqual(result, (500, None))
        self.assertEqual(status, 400)  # The router's existing API error framing.
        self.assertEqual(json.loads(body)["error"]["message"], "EngineCore encountered an issue")
        self.assertEqual(capture["stream_handoffs"], 2)
        self.assertEqual(capture["peers_away"], ["peer-0", "peer-1"])

    def test_http_and_sse_500_share_the_budget_and_http_504_does_not_spend_it(self):
        result, (status, body), capture = self.dispatch([
            self.http_500(),
            upstream_response(b"{}", status=504, content_type="application/json"),
            upstream_response(stream_error(500)),
            upstream_response(stream_error(500)),
        ], stream=True)
        self.assertEqual(result, (500, "upstream_error:first peer error"))
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["message"], "first peer error")
        self.assertEqual(capture["stream_handoffs"], 2)
        self.assertEqual(capture["peers_away"], ["peer-0", "peer-1", "peer-2"])

    def test_committed_sse_500_stays_on_serving_peer(self):
        result, (status, body), capture = self.dispatch([
            upstream_response(OPENAI_OUTPUT + stream_error(500) + DONE),
        ], stream=True)
        self.assertEqual(result, (200, "upstream_error:first peer error"))
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(OPENAI_OUTPUT))
        self.assertIn(b"first peer error", body)
        self.assertNotIn("stream_handoffs", capture)

    def test_no_http_500_retry_without_budget_or_another_peer(self):
        for retries, peers in ((0, 20), (2, 1)):
            with self.subTest(retries=retries, peers=peers), \
                    patch.object(router, "STREAM_HANDOFF_MAX_RETRIES", retries):
                result, _, capture = self.dispatch([self.http_500()], stream=False, peer_count=peers)
                self.assertEqual(result, (500, None))
                self.assertNotIn("stream_handoffs", capture)


@patch.multiple(router, AFFINITY_QUEUE_LEAD=5.0, AFFINITY_QUEUE_LEAD_HEAVY=6.0,
                AFFINITY_KV_ESCAPE_USAGE=0.85, AFFINITY_CAPACITY_MARGIN=2,
                AFFINITY_SATURATION_HEADROOM=1.0, KV_METRICS_STALE_MAX_SECONDS=15.0,
                KV_PRESSURE_THRESHOLD=0.70, KV_PRESSURE_MAX_PENALTY=12.0)
class StickyAffinityTests(RouterConfigTestCase):
    def setUp(self):
        self.config = self.make_config([{"name": name} for name in ("sticky", "alternate", "third")])
        self.sticky, self.alternate, self.third = self.config.fusion_peers

    def ranked(self, scores, depths):
        return self.config._order_by_load(self.config.fusion_peers, scores, None,
                                          sticky=self.sticky.name, raw_depths=depths)

    def test_pressure_escape_preserves_scored_order_even_at_capacity(self):
        self.sticky._health = {"max_active": 24}
        self.sticky.set_kv_usage(0.85)
        self.alternate.set_kv_usage(0.20)
        self.third.set_kv_usage(0.95)
        # The first peer by score differs from the shallowest queue.
        self.assertEqual(self.ranked([28, 26, 25], [22, 19, 21]), [2, 1, 0])

    def test_pressure_escape_requires_a_readable_better_peer(self):
        for sticky, alternate, alternate_depth, expected in (
            (None, 0.20, 5, 0),
            (0.84, 0.20, 5, 0),
            (0.95, None, 5, 1),
            (0.95, 0.90, 5, 1),
            (0.95, 0.901, 5, 0),
            (0.95, 0.20, None, 0),
        ):
            with self.subTest(sticky=sticky, alternate=alternate, depth=alternate_depth), \
                    patch.object(self.sticky, "kv_usage", return_value=sticky), \
                    patch.object(self.alternate, "kv_usage", return_value=alternate):
                # The third peer has no readable load or KV usage.
                scores = [10, 6 if alternate_depth is not None else None, None]
                self.assertEqual(self.ranked(scores, [6, alternate_depth, None])[0], expected)

    def test_peer_order_applies_kv_penalty_before_affinity_escape(self):
        self.sticky._remote_load = Mock(return_value=2.0)
        self.alternate._remote_load = Mock(return_value=4.0)
        self.sticky.set_kv_usage(0.95)
        self.alternate.set_kv_usage(0.20)
        self.config.remember_peer("chat", self.sticky.name)
        peers, loads = self.config.peer_order("chat")
        self.assertEqual(peers, [self.alternate, self.sticky, self.third])
        self.assertEqual(loads, [4.0, 2.0, None])

    def test_capacity_margin_promotes_highest_ranked_peer_with_best_depth(self):
        for capacity, depth, other_depth, expected in (
            (24, 21, 19, [0, 2, 1]),
            (24, 22, 19, [2, 0, 1]),
            (24, 23, 19, [2, 0, 1]),
            (24, 25, 24, [0, 2, 1]),
            (2, 1, 0, [2, 0, 1]),
        ):
            with self.subTest(capacity=capacity, depth=depth, other_depth=other_depth):
                self.sticky._health = {"max_active": capacity}
                self.assertEqual(self.ranked([1, 3, 2], [depth, other_depth, other_depth]), expected)

    def test_raw_queue_lead_keeps_inclusive_regular_and_heavy_boundaries(self):
        self.alternate._remote_load = Mock(return_value=2.0)
        for request_bytes, depth, expected in (
            (0, 7, self.sticky), (0, 8, self.alternate),
            (router.AFFINITY_HEAVY_BYTES, 8, self.sticky),
            (router.AFFINITY_HEAVY_BYTES, 9, self.alternate),
        ):
            with self.subTest(request_bytes=request_bytes, depth=depth):
                self.config.remember_peer("chat", self.sticky.name)
                self.sticky._remote_load = Mock(return_value=depth)
                self.assertIs(self.config.peer_order("chat", request_bytes=request_bytes)[0][0], expected)


class StallThresholdTests(unittest.TestCase):
    def assert_stall_threshold(self, running, threshold):
        with tempfile.TemporaryDirectory() as directory, patch.object(prober, "say") as say, \
                patch.object(prober, "FAILS", 2):
            state = prober.Prober(directory, {"peer": ("worker.test", 19390)})
            result = {"peer": {"healthy": True, "metrics": (running, 100.0, 20.0)}}
            state.step(result, now=0.0)
            state.step(result, now=threshold - 0.01)
            say.assert_not_called()
            flag = Path(directory, "DRAIN-peer")
            self.assertFalse(flag.exists())
            state.step(result, now=threshold)
            stall, drain = say.call_args_list
            self.assertEqual(stall.args, ("stall_detected",))
            self.assertEqual(stall.kwargs["stall_threshold"], threshold)
            self.assertEqual(stall.kwargs["running"], running)
            self.assertEqual(drain.args, ("drain",))
            self.assertEqual(flag.read_text(), prober.PROBER_SENTINEL)
            state.step(result, now=threshold + 5)
            self.assertEqual(say.call_count, 2)

    @patch.multiple(prober, STALL_SECONDS=120.0, STALL_LOW_CONCURRENCY_MAX=3,
                    STALL_SECONDS_LOW_CONCURRENCY=240.0, STALL_SINGLE_CONCURRENCY_MAX=1,
                    STALL_SECONDS_SINGLE_CONCURRENCY=450.0)
    def test_default_thresholds_and_start_event(self):
        for running, threshold in ((1, 450.0), (2, 240.0), (3, 240.0), (5, 120.0)):
            with self.subTest(running=running):
                self.assert_stall_threshold(running, threshold)
        with patch.object(prober, "Prober"), patch.object(prober, "say") as say, \
                patch.object(prober, "probe_all", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                prober.main()
            self.assertEqual(say.call_args.args, ("start",))
            self.assertEqual(say.call_args.kwargs["stall_threshold"], 120.0)
            self.assertEqual(say.call_args.kwargs["stall_threshold_low_concurrency"], 240.0)
            self.assertEqual(say.call_args.kwargs["stall_low_concurrency_max"], 3)

    @patch.multiple(prober, STALL_SECONDS=90.0, STALL_LOW_CONCURRENCY_MAX=3,
                    STALL_SECONDS_LOW_CONCURRENCY=240.0, STALL_SINGLE_CONCURRENCY_MAX=0)
    def test_override_extends_threshold_through_the_configured_concurrency(self):
        self.assert_stall_threshold(3, 240.0)
        self.assert_stall_threshold(4, 90.0)
        for low_threshold in (60.0, 0.0):
            with self.subTest(low_threshold=low_threshold), \
                    patch.object(prober, "STALL_SECONDS_LOW_CONCURRENCY", low_threshold):
                self.assert_stall_threshold(1, 90.0)

    def test_iteration_tokens_progress_prevents_false_stall_during_1m_chunked_prefill(self):
        body_t0 = (
            'vllm:num_requests_running{engine="0"} 1.0\n'
            'vllm:prompt_tokens_total{engine="0"} 130477320.0\n'
            'vllm:generation_tokens_total{engine="0"} 371082.0\n'
            'vllm:iteration_tokens_total_count{engine="0"} 51000.0\n'
            'vllm:iteration_tokens_total_sum{engine="0"} 18100000.0\n'
        )
        body_t1 = (
            'vllm:num_requests_running{engine="0"} 1.0\n'
            'vllm:prompt_tokens_total{engine="0"} 130477320.0\n'
            'vllm:generation_tokens_total{engine="0"} 371082.0\n'
            'vllm:iteration_tokens_total_count{engine="0"} 51001.0\n'
            'vllm:iteration_tokens_total_sum{engine="0"} 18108192.0\n'
        )
        m0 = prober.parse_vllm_progress_metrics(body_t0)
        m1 = prober.parse_vllm_progress_metrics(body_t1)
        self.assertEqual(m0, (1.0, 130477320.0, 371082.0, 51000.0, 18100000.0))
        self.assertEqual(m1, (1.0, 130477320.0, 371082.0, 51001.0, 18108192.0))
        with tempfile.TemporaryDirectory() as directory, patch.object(prober, "say") as say:
            instance = prober.Prober(directory=directory, peers={"node2-b": ("198.51.100.12", 19420)})
            # Simulate 1M chunked prefill where prompt/gen stay flat but iteration_tokens ticks every 100s.
            instance.step({"node2-b": {"healthy": True, "metrics": m0}}, now=0.0)
            instance.step({"node2-b": {"healthy": True, "metrics": m1}}, now=100.0)
            m2 = (1.0, 130477320.0, 371082.0, 51002.0, 18116384.0)
            instance.step({"node2-b": {"healthy": True, "metrics": m2}}, now=200.0)
            m3 = (1.0, 130477320.0, 371082.0, 51003.0, 18124576.0)
            instance.step({"node2-b": {"healthy": True, "metrics": m3}}, now=300.0)
            self.assertFalse(Path(directory, "DRAIN-node2-b").exists())
            # The last iteration restarts the 450s single-concurrency stall window.
            instance.step({"node2-b": {"healthy": True, "metrics": m3}}, now=749.9)
            self.assertFalse(Path(directory, "DRAIN-node2-b").exists())
            instance.step({"node2-b": {"healthy": True, "metrics": m3}}, now=750.0)
            self.assertTrue(Path(directory, "DRAIN-node2-b").exists())
            stall_events = [c.kwargs for c in say.call_args_list if c.args == ("stall_detected",)]
            self.assertEqual(len(stall_events), 1)
            self.assertEqual(stall_events[0]["iteration_count"], 51003.0)
            self.assertEqual(stall_events[0]["iteration_tokens"], 18124576.0)


class EnvironmentTests(unittest.TestCase):
    def test_new_defaults_and_environment_overrides(self):
        command = [sys.executable, "-c", """
import json
import backup_router as r
import remote_engine_prober as p
print(json.dumps([r.STREAM_HANDOFF_MAX_RETRIES, r.AFFINITY_KV_ESCAPE_USAGE, r.AFFINITY_CAPACITY_MARGIN,
                  p.STALL_SECONDS, p.STALL_SECONDS_LOW_CONCURRENCY, p.STALL_LOW_CONCURRENCY_MAX,
                  sorted(p.HEAVY_PEERS), p.STALL_SECONDS_HEAVY, p.STALL_HEAVY_CONCURRENCY_MAX,
                  p.STALL_SECONDS_SINGLE_CONCURRENCY, p.STALL_SINGLE_CONCURRENCY_MAX,
                  r.AFFINITY_WEIGHTED_LEAD, r.AFFINITY_WEIGHTED_MIN_RAW_DEPTH]))
"""]
        overrides = {
            "ROUTER_STREAM_HANDOFF_MAX_RETRIES": "1", "ROUTER_AFFINITY_KV_ESCAPE_USAGE": "0.92",
            "ROUTER_AFFINITY_CAPACITY_MARGIN": "-3", "PROBER_STALL_SECONDS": "100",
            "PROBER_STALL_SECONDS_LOW_CONCURRENCY": "240", "PROBER_STALL_LOW_CONCURRENCY_MAX": "2",
            "PROBER_HEAVY_PEERS": " heavy-b, , heavy-a ", "PROBER_STALL_SECONDS_HEAVY": "360",
            "PROBER_STALL_HEAVY_CONCURRENCY_MAX": "6", "ROUTER_AFFINITY_WEIGHTED_LEAD": "32",
            "PROBER_STALL_SECONDS_SINGLE_CONCURRENCY": "480", "PROBER_STALL_SINGLE_CONCURRENCY_MAX": "2",
            "ROUTER_AFFINITY_WEIGHTED_MIN_RAW_DEPTH": "-1",
        }
        env = {key: value for key, value in os.environ.items() if key not in overrides}
        for config, expected in (
            (env, [2, 0.85, 2, 120.0, 240.0, 3,
                   ["node1-b", "node2-b"],
                   300.0, 4, 450.0, 1, 24.0, 2.0]),
            ({**env, **overrides}, [1, 0.92, 0, 100.0, 240.0, 2,
                                   ["heavy-a", "heavy-b"], 360.0, 6, 480.0, 2, 32.0, 0.0]),
        ):
            self.assertEqual(json.loads(subprocess.check_output(command, cwd=HERE, env=config, timeout=5)),
                             expected)


class RejectionSamplerPatchTests(unittest.TestCase):
    def test_index_guards_and_token_clamps_compile_without_gpu_packages(self):
        path = HERE.parent / "engine_patches/patch/rejection_sampler_utils.py"
        tree = ast.parse(path.read_text())
        functions = {node.name: ast.unparse(node) for node in tree.body if isinstance(node, ast.FunctionDef)}
        with tempfile.TemporaryDirectory() as directory:
            py_compile.compile(str(path), cfile=str(Path(directory, "sampler.pyc")), doraise=True)

        global_argmax = functions["_compute_global_target_argmax"]
        insert = functions["_insert_resampled_kernel"]
        self.assertIn("logit_idx = logit_idx.to(tl.int64)", global_argmax)
        self.assertIn("blocks_mask & (local_max == local_max)", global_argmax)
        for source, argmax, blocks in (
            (global_argmax, "max_block_idx", "vocab_num_blocks"),
            (insert, "resampled_max_block_idx", "resample_num_blocks"),
        ):
            self.assertIn(f"valid_idx = ({argmax} >= 0) & ({argmax} < {blocks})", source)
            self.assertIn(f"safe_block_idx = tl.where(valid_idx, {argmax}, 0).to(tl.int64)", source)
            self.assertIn(f"safe_block_idx, mask=(safe_block_idx >= 0) & (safe_block_idx < {blocks}), other=0",
                          source)
        for guard in (
            "tl.program_id(0).to(tl.int64)", "tl.load(num_sampled_ptr + req_idx).to(tl.int64)",
            "tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)",
            "tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)",
            "if start_idx >= end_idx:", "tl.maximum(num_sampled, 0)",
            "tl.minimum(num_sampled, sampled_stride - 1)", "tl.maximum(end_idx - 1, start_idx)",
            "tl.minimum(start_idx + num_sampled, max_token_idx)",
            "num_sampled = resample_token_idx - start_idx",
            "tl.maximum(tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64), 0)",
            "mask & (resampled_local_max == resampled_local_max)",
        ):
            self.assertIn(guard, insert)
        clamp = "token_id = tl.minimum(tl.maximum(block_idx * BLOCK_SIZE + idx, 0), vocab_size - 1)"
        for name in ("_compute_local_logits_stats_kernel", "_resample_kernel"):
            self.assertIn(clamp, functions[name])

    def test_both_launchers_mount_sampler_and_pass_default_and_override(self):
        with tempfile.TemporaryDirectory() as directory:
            docker = Path(directory, "docker")
            docker.write_text('#!/bin/bash\n[ "$1" != inspect ] || exit 1\n[ "$1" = run ] || exit 0\n'
                              'exec "$TEST_PYTHON" -c \'import json, sys; print(json.dumps(sys.argv[1:]))\' "$@"\n')
            docker.chmod(0o755)
            for script, args in (("launch_local_tp2.sh.template", ("node1", "a")),
                                 ("launch_multi_tp2.sh.template", ("a",))):
                source = (HERE.parent / "engine_patches" / script).read_text()
                for override in (None, "16384"):
                    with self.subTest(script=script, override=override):
                        env = {**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
                               "ENGINE_BASE": directory, "ENGINE_IMAGE": "example",
                               "TEST_PYTHON": sys.executable, "VLLM_API_KEY": Path(directory).name}
                        env.pop("MAX_BATCHED_TOKENS", None)
                        if override is not None:
                            env["MAX_BATCHED_TOKENS"] = override
                        result = subprocess.run(["bash", "-c", source, "launcher-test", *args],
                                                env=env, cwd=directory, capture_output=True, text=True, timeout=10)
                        self.assertEqual(result.returncode, 0, result.stderr)
                        run, = (json.loads(line) for line in result.stdout.splitlines() if line.startswith("["))
                        flags = list(zip(run, run[1:]))
                        self.assertIn(("-v", f"{directory}/patch/rejection_sampler_utils.py:"
                                             f"/opt/vllm/{KERNEL_PATH}:ro"), flags)
                        self.assertIn(("-e", f"MAX_BATCHED_TOKENS={override or '8192'}"), flags)
                        payload = shlex.split(run[-1].replace("\\\n", " "))
                        self.assertEqual(payload[payload.index("--max-num-batched-tokens") + 1],
                                         "${MAX_BATCHED_TOKENS}")


if __name__ == "__main__":
    unittest.main()
