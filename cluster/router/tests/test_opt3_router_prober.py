from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from cluster.router import remote_engine_prober as prober
from test_router_audit_fixes import make_handler, read_wire_response


DONE = b"data: [DONE]\n\n"
HEARTBEAT = b": first peer heartbeat\n\n"


def event(obj, name=None):
    prefix = f"event: {name}\n".encode() if name else b""
    return prefix + b"data: " + json.dumps(obj).encode() + b"\n\n"


def stream_error(code=None):
    error = {"message": "first peer error"}
    if code is not None:
        error["code"] = code
    return event({"error": error})


OPENAI_OUTPUT = event({"choices": [{"delta": {"content": "backup output"}}]})
ANTHROPIC_OUTPUT = event({"type": "content_block_delta", "index": 0,
                          "delta": {"type": "text_delta", "text": "backup output"}},
                         "content_block_delta")
MESSAGE_STOP = event({"type": "message_stop"}, "message_stop")
USAGE_ONLY = event({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 0}})


def upstream_response(body=b"", *, status=200, content_type="text/event-stream", reset=False):
    response = BytesIO(body)
    response.status = status
    response.getheader = {"Content-Type": content_type}.get
    if reset:
        def readline():
            line = BytesIO.readline(response)
            if not line:
                raise ConnectionResetError("upstream reset")
            return line

        response.readline = readline
    return response


class StreamHandoffTests(unittest.TestCase):
    def setUp(self):
        hold = patch.object(router, "SSE_HOLD_SECONDS", 60)
        retries = patch.object(router, "STREAM_HANDOFF_MAX_RETRIES", 2)
        for setting in (hold, retries):
            setting.start()
            self.addCleanup(setting.stop)

    def dispatch(self, responses, *, anthropic=False, peer_count=None, shared=False,
                 caller_poll=None, route=False):
        count = len(responses) if peer_count is None else peer_count
        peers = []
        for index in range(count):
            host = 0 if shared else index
            peers.append(router.Peer(f"peer-{index}", f"http://openai-{host}.test/v1",
                                     f"http://anthropic-{host}.test/v1"))

        def peer_order(*args, reserve_weight, is_giant, **kwargs):
            peers[0].enter(reserve_weight, is_giant=is_giant)
            return peers, [0.0] * len(peers)

        config = Mock(fusion_peers=peers, capture_dir=None, router_api_key=None,
                      fusion_model="model", moa_mode=None, fusion_extra={}, thinking_policy_file=None,
                      lookup=Mock(return_value=("model", {"family": "fusion"})))
        config.peer_order.side_effect = peer_order
        config.recall_peer.return_value = None
        handler = make_handler(config)
        handler.affinity_key = "turn-one"
        handler.maintenance_waited = 0.0
        if caller_poll is not None:
            handler._poll_caller.side_effect = caller_poll
        sub_path = "/messages" if anthropic else "/chat/completions"
        handler.path = "/v1" + sub_path

        connections = [Mock(sock=None, getresponse=Mock(return_value=response))
                       for response in responses]
        with patch.object(router, "connect", side_effect=[(conn, sub_path) for conn in connections]) as connect:
            if route:
                handler.read_body = Mock(return_value=b'{"model":"model","stream":true}')
                handler.authorized = Mock(return_value=True)
                with patch.object(router, "log") as log:
                    handler.route("anthropic" if anthropic else "openai", sub_path)
                result = handler.capture_info["internal_status"], handler.capture_info["note"]
                logged = log.call_args.kwargs
                self.assertEqual(logged["stream_handoffs"], 1)
                self.assertEqual(logged["peer"], "peer-1")
                self.assertEqual(logged["peers_away"], ["peer-0"])
            else:
                result = handler.relay_fusion(sub_path, {}, "model", "fusion", True, anthropic)
        for conn in connections[:connect.call_count]:
            conn.close.assert_called_once_with()
        for peer in peers:
            self.assertEqual(peer._inflight, 0)
        bases = [attempt.args[0] for attempt in connect.call_args_list]
        return handler, result, bases

    def test_retryable_precommit_failure_returns_only_the_healthy_stream(self):
        cases = [(False, HEARTBEAT + stream_error(code), False)
                 for code in (429, 502, 503, 504, None, "unavailable")]
        cases += [(False, HEARTBEAT, False), (False, HEARTBEAT, True),
                  (False, HEARTBEAT + DONE, False), (True, MESSAGE_STOP, False)]
        for anthropic, first_body, reset in cases:
            with self.subTest(anthropic=anthropic, body=first_body, reset=reset):
                healthy_body = ANTHROPIC_OUTPUT + MESSAGE_STOP if anthropic else OPENAI_OUTPUT + DONE
                handler, result, bases = self.dispatch([
                    upstream_response(first_body, reset=reset), upstream_response(healthy_body),
                ], anthropic=anthropic)
                self.assertEqual(result, (200, None))
                self.assertEqual(read_wire_response(handler), (200, healthy_body))
                self.assertEqual(len(bases), 2)
                self.assertEqual(handler.capture_info["stream_handoffs"], 1)
                self.assertEqual(handler.capture_info["fusion_peer"], "peer-1")
                self.assertEqual(handler.capture_info["peers_away"], ["peer-0"])
                handler.config.remember_peer.assert_called_once_with("turn-one", "peer-1")
                handler.config.record_turn1_seed.assert_called_once_with("turn-one", "peer-1")

    def test_handoff_leaves_headers_body_and_delivery_untouched(self):
        handler = make_handler()
        upstream = router.ActiveUpstream()
        result = handler._relay_fusion_response(
            upstream_response(USAGE_ONLY + DONE), "model", "fusion", False, None, upstream,
            strip_synthetic_usage=True, allow_stream_handoff=True,
        )
        self.assertEqual(result, (0, router.PEER_AWAY_STREAM))
        self.assertFalse(handler._headers_sent)
        self.assertFalse(upstream.delivered)
        self.assertFalse(upstream.done.is_set())
        self.assertEqual(handler.wfile.getvalue(), b"")
        self.assertEqual(handler.capture_info, {})

    def test_failed_attempt_telemetry_is_absent_from_the_serving_attempt(self):
        handler, result, _ = self.dispatch([
            upstream_response(USAGE_ONLY + stream_error(503)),
            upstream_response(OPENAI_OUTPUT + DONE),
        ], route=True)
        self.assertEqual(result, (200, None))
        self.assertEqual(read_wire_response(handler), (200, OPENAI_OUTPUT + DONE))
        for key in ("usage", "finish_reason", "synthetic_usage_stripped"):
            self.assertNotIn(key, handler.capture_info)

    def test_healthy_attempt_captures_usage_staged_before_commit(self):
        handler, result, bases = self.dispatch([
            upstream_response(USAGE_ONLY + OPENAI_OUTPUT + DONE),
        ], peer_count=2)
        self.assertEqual(result, (200, None))
        self.assertEqual(len(bases), 1)
        self.assertEqual(read_wire_response(handler), (200, OPENAI_OUTPUT + DONE))
        self.assertEqual(handler.capture_info["usage"]["prompt_tokens"], 7)
        self.assertTrue(handler.capture_info["synthetic_usage_stripped"])

    def test_client_errors_do_not_handoff(self):
        for code in (400, 401, 403, 404, 422):
            with self.subTest(code=code):
                handler, result, bases = self.dispatch([
                    upstream_response(stream_error(code)),
                ], peer_count=2)
                self.assertEqual(result, (code, "upstream_error:first peer error"))
                self.assertEqual(len(bases), 1)
                self.assertNotIn("stream_handoffs", handler.capture_info)
                status, body = read_wire_response(handler)
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(body)["error"], {
                    "type": "invalid_request_error", "message": "first peer error",
                })

    def test_caller_disconnect_wins_at_each_precommit_failure(self):
        for body, reset in ((stream_error(503), False), (DONE, False), (b"", True), (b"", False)):
            with self.subTest(body=body, reset=reset):
                def poll(upstream):
                    if handler_poll_checks.pop(0):
                        upstream.cancel()

                handler_poll_checks = [False, False, False, True]
                handler, result, bases = self.dispatch([
                    upstream_response(body, reset=reset),
                ], peer_count=2, caller_poll=poll)
                self.assertEqual(result, (499, "caller_gone"))
                self.assertEqual(len(bases), 1)
                self.assertFalse(handler._headers_sent)
                self.assertEqual(handler.wfile.getvalue(), b"")
                self.assertNotIn("stream_handoffs", handler.capture_info)

    def test_postcommit_errors_and_truncations_remain_on_the_same_stream(self):
        for tail, reset, note in ((stream_error(503) + DONE, False, "upstream_error:first peer error"),
                                  (b"", True, "truncated:ConnectionResetError"),
                                  (b"", False, "truncated:no_terminator")):
            with self.subTest(tail=tail, reset=reset):
                handler, result, bases = self.dispatch([
                    upstream_response(OPENAI_OUTPUT + tail, reset=reset),
                ], peer_count=2)
                self.assertEqual(result, (200, note))
                self.assertEqual(len(bases), 1)
                status, body = read_wire_response(handler)
                self.assertEqual(status, 200)
                self.assertTrue(body.startswith(OPENAI_OUTPUT))
                self.assertIn(b'"error":', body)
                self.assertNotIn("stream_handoffs", handler.capture_info)

    def test_retry_budget_exhaustion_preserves_final_error_framing(self):
        for anthropic, terminator, wire_status in ((False, DONE, 400), (True, MESSAGE_STOP, 502)):
            with self.subTest(anthropic=anthropic):
                handler, result, bases = self.dispatch([
                    upstream_response(terminator) for _ in range(3)
                ], peer_count=4, anthropic=anthropic)
                self.assertEqual(result, (502, "empty_stream:no_output"))
                self.assertEqual(len(bases), 3)
                self.assertEqual(handler.capture_info["stream_handoffs"], 2)
                self.assertEqual(handler.capture_info["peers_away"], ["peer-0", "peer-1"])
                self.assertEqual(read_wire_response(handler)[0], wire_status)

    def test_shared_endpoint_is_not_retried(self):
        handler, result, bases = self.dispatch([
            upstream_response(MESSAGE_STOP),
        ], peer_count=3, anthropic=True, shared=True)
        self.assertEqual(result, (502, "empty_stream:no_output"))
        self.assertEqual(len(bases), 1)
        self.assertEqual(read_wire_response(handler)[0], 502)
        self.assertNotIn("stream_handoffs", handler.capture_info)

    @patch.object(router, "STREAM_HANDOFF_MAX_RETRIES", 0)
    def test_disabled_handoff_returns_first_sse_error(self):
        handler, result, bases = self.dispatch([
            upstream_response(stream_error(504)),
        ], peer_count=2)
        self.assertEqual(result, (504, "upstream_error:first peer error"))
        self.assertEqual(len(bases), 1)
        self.assertEqual(read_wire_response(handler)[0], 400)
        self.assertNotIn("stream_handoffs", handler.capture_info)

    def test_http_504_handoff_does_not_spend_the_sse_budget(self):
        handler, result, bases = self.dispatch([
            upstream_response(b"{}", status=504, content_type="application/json"),
            upstream_response(stream_error(503)),
            upstream_response(DONE),
            upstream_response(OPENAI_OUTPUT + DONE),
        ])
        self.assertEqual(result, (200, None))
        self.assertEqual(len(bases), 4)
        self.assertEqual(handler.capture_info["stream_handoffs"], 2)
        self.assertEqual(handler.capture_info["peers_away"], ["peer-0", "peer-1", "peer-2"])


class ProberDiscoveryTests(unittest.TestCase):
    def test_template_metrics_drive_probe_addresses_and_lanes(self):
        config = Path(__file__).resolve().parents[1] / "backup_router.template.json"
        with patch.dict(os.environ, {"FUSION_ROUTER_CONFIG": str(config)}, clear=True):
            peers, lanes = prober.load_engines()
        self.assertEqual(peers, {"node1-a": ("127.0.0.1", 19390), "node1-b": ("127.0.0.1", 19400),
                                 "node2-a": ("198.51.100.12", 19390), "node2-b": ("198.51.100.12", 19400)})
        self.assertEqual(lanes, ["node1-b", "node2-b"])

    def test_explicit_override_wins_and_rejects_unsafe_flag_names(self):
        with patch.dict(os.environ, {"FUSION_ROUTER_CONFIG": "missing.json"}, clear=True):
            with self.assertRaises(FileNotFoundError):
                prober.load_engines()
            os.environ["FUSION_PROBER_ENGINES_JSON"] = '{"engine-a": ["worker.test", 19390]}'
            self.assertEqual(prober.load_engines()[0], {"engine-a": ("worker.test", 19390)})
            for name, port in (("../flag", 19390), ("bad-port", 65536), ("bool", True)):
                os.environ["FUSION_PROBER_ENGINES_JSON"] = json.dumps({name: ["worker.test", port]})
                with self.subTest(name=name), self.assertRaises(ValueError):
                    prober.load_engines()

    def test_default_lookup_and_local_fallback(self):
        with tempfile.TemporaryDirectory() as root, patch.object(prober, "D", root), \
                patch.dict(os.environ, {}, clear=True):
            self.assertEqual(prober.load_engines()[0], {"node1-a": ("127.0.0.1", 19390),
                                                       "node1-b": ("127.0.0.1", 19400)})
            peers = [{"name": "peer", "metrics_url": "http://engine.test:8080/metrics"}]
            Path(root, "backup_router.json").write_text(json.dumps(
                {"fusion": {"peers": peers, "heavy_lane_peers": ["peer"]}}), encoding="utf-8")
            self.assertEqual(prober.load_engines(), ({"peer": ("engine.test", 8080)}, ["peer"]))


class ProberMetricsTests(unittest.TestCase):
    sample = r'''
# HELP vllm:num_requests_running sample

vllm:num_requests_running{engine="0",model_name="model } \"tag\""} 1.0
vllm:num_requests_running{engine="1"} 2e0 1734000000000
vllm:num_requests_running_foo 999
vllm:num_requests_running{engine="2"} NaN
vllm:num_requests_running{engine="3"} -9
vllm:prompt_tokens_total{engine="0"} 6.6038553e+07
vllm:prompt_tokens_total{engine="1"} 7.0
vllm:prompt_tokens_by_source 999
vllm:prompt_tokens_total{engine="2"} +Inf
vllm:generation_tokens_total 142376.0
vllm:generation_tokens_total{engine="1"} 2.5 1734000000000
vllm:generation_tokens_total{engine="2"} -Inf
'''
    totals = (3.0, 66038560.0, 142378.5)

    def test_parse_exact_names_and_sum_valid_labeled_and_unlabeled_samples(self):
        for body in (self.sample, self.sample.encode()):
            with self.subTest(body_type=type(body)):
                result = prober.parse_vllm_progress_metrics(body)
                self.assertEqual(result, self.totals)
                self.assertTrue(all(isinstance(value, float) for value in result))

    def test_parse_requires_valid_sample_for_all_three_metrics(self):
        prefix = "vllm:num_requests_running 0\nvllm:prompt_tokens_total 0\n"
        for missing_or_invalid in (
            "",
            "vllm:generation_tokens_total_extra 0",
            "vllm:generation_tokens_total bad",
            "vllm:generation_tokens_total NaN",
            "vllm:generation_tokens_total -1",
        ):
            with self.subTest(sample=missing_or_invalid):
                self.assertIsNone(prober.parse_vllm_progress_metrics(prefix + missing_or_invalid))

    @patch.object(prober.http.client, "HTTPConnection")
    def test_metrics_http_success_is_bounded_and_closes_connection(self, connection):
        peer_conn = connection.return_value
        response = peer_conn.getresponse.return_value
        response.status = 200
        response.read.return_value = self.sample.encode()

        self.assertEqual(prober.probe_metrics("host", 19390), self.totals)
        connection.assert_called_once_with("host", 19390, timeout=prober.METRICS_TIMEOUT)
        peer_conn.request.assert_called_once_with("GET", "/metrics")
        response.read.assert_called_once_with(prober.METRICS_MAX_BYTES)
        peer_conn.close.assert_called_once_with()

    @patch.object(prober.http.client, "HTTPConnection")
    def test_capped_scrape_ignores_a_partial_sample(self, connection):
        body = self.sample.encode() + b"vllm:num_requests_running 99"
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = body
        with patch.object(prober, "METRICS_MAX_BYTES", len(body)):
            self.assertEqual(prober.probe_metrics("host", 19390), self.totals)

    @patch.object(prober.http.client, "HTTPConnection")
    def test_metrics_http_non_success_and_invalid_payload_are_unavailable(self, connection):
        peer_conn = connection.return_value
        response = peer_conn.getresponse.return_value
        response.status = 503
        self.assertIsNone(prober.probe_metrics("host", 19390))
        response.read.assert_not_called()
        peer_conn.close.assert_called_once_with()

        peer_conn.reset_mock()
        response.status = 200
        response.read.return_value = b"<html>missing metrics</html>"
        self.assertIsNone(prober.probe_metrics("host", 19390))
        peer_conn.close.assert_called_once_with()

    @patch.object(prober.http.client, "HTTPConnection")
    def test_metrics_transport_failures_are_unavailable_and_close_connection(self, connection):
        peer_conn = connection.return_value
        for failure in (TimeoutError(), OSError(), prober.http.client.HTTPException()):
            with self.subTest(failure=type(failure)):
                peer_conn.reset_mock()
                peer_conn.getresponse.side_effect = failure
                self.assertIsNone(prober.probe_metrics("host", 19390))
                peer_conn.close.assert_called_once_with()

    @patch.object(prober, "probe_metrics")
    @patch.object(prober, "probe")
    def test_probe_peer_scrapes_only_healthy_enabled_peers(self, health, metrics):
        address = ("host", 19390)
        with patch.object(prober, "STALL_SECONDS", 90.0):
            health.return_value = False
            self.assertEqual(prober.probe_peer(*address), {"healthy": False, "metrics": None})
            metrics.assert_not_called()

            health.return_value = True
            metrics.return_value = self.totals
            self.assertEqual(prober.probe_all({"worker": address}), {
                "worker": {"healthy": True, "metrics": self.totals},
            })
            metrics.assert_called_once_with(*address)

            metrics.return_value = None
            self.assertEqual(prober.probe_peer(*address), {"healthy": True, "metrics": None})

        metrics.reset_mock()
        with patch.object(prober, "STALL_SECONDS", 0.0):
            self.assertEqual(prober.probe_peer(*address), {"healthy": True, "metrics": None})
            metrics.assert_not_called()

        self.assertEqual(prober.probe_all({"worker": address}, probe_fn=lambda *_: True), {
            "worker": True,
        })


class ProberStallTests(unittest.TestCase):
    peer = "worker"
    address = ("127.0.0.1", 19390)
    frozen = (2.0, 100.0, 20.0)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.flag = self.directory / ("DRAIN-" + self.peer)
        for name, value in (
            ("STALL_SECONDS", 90.0), ("STALL_SECONDS_LOW_CONCURRENCY", 180.0),
            ("STALL_LOW_CONCURRENCY_MAX", 2), ("STALL_SINGLE_CONCURRENCY_MAX", 0),
            ("FAILS", 2), ("OKS", 2),
        ):
            patcher = patch.object(prober, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        say = patch.object(prober, "say")
        self.say = say.start()
        self.addCleanup(say.stop)
        self.state = prober.Prober(self.directory, {self.peer: self.address})

    def tick(self, now, metrics=frozen, healthy=True):
        self.state.step({self.peer: {"healthy": healthy, "metrics": metrics}}, now=now)

    def stall(self):
        self.tick(0)
        self.tick(180)

    def events(self, event):
        return [call.kwargs for call in self.say.call_args_list if call.args == (event,)]

    def test_frozen_busy_peer_drains_at_threshold_and_publishes_complete_sentinel(self):
        self.tick(0)
        self.tick(179.9, (1.0, 100.0, 20.0))
        self.assertFalse(self.flag.exists())

        original_link = os.link
        with patch.object(prober.os, "fsync", wraps=os.fsync) as fsync:
            def link_complete_sentinel(source, destination):
                fsync.assert_called_once()
                self.assertEqual(Path(source).read_bytes(), b"prober-auto\n")
                original_link(source, destination)

            with patch.object(prober.os, "link", side_effect=link_complete_sentinel) as link:
                self.tick(180)
                self.tick(210)
                link.assert_called_once()

        self.assertEqual(self.flag.read_bytes(), b"prober-auto\n")
        self.assertEqual(list(self.directory.iterdir()), [self.flag])
        self.assertIn(self.peer, self.state.mine)
        self.assertEqual(self.events("stall_detected"), [{
            "peer": self.peer, "upstream": "127.0.0.1:19390", "running": 2.0,
            "stalled_seconds": 180.0, "stall_threshold": 180.0,
            "prompt_tokens": 100.0, "generation_tokens": 20.0,
        }])
        self.assertEqual(self.events("drain"), [{
            "peer": self.peer, "upstream": "127.0.0.1:19390", "after_failures": 2,
            "reason": "stall",
        }])

    def test_idle_and_counter_progress_each_restart_the_stall_window(self):
        self.tick(0)
        self.tick(180, (2.0, 101.0, 20.0))
        self.tick(360, (2.0, 101.0, 21.0))
        self.tick(540, (0.0, 101.0, 21.0))
        self.tick(700, (0.0, 101.0, 21.0))
        self.tick(800, (2.0, 101.0, 21.0))
        self.tick(979, (2.0, 101.0, 21.0))
        self.assertFalse(self.flag.exists())
        self.assertEqual(self.events("stall_detected"), [])

        self.tick(980, (2.0, 101.0, 21.0))
        self.assertTrue(self.flag.exists())

    def test_step_uses_monotonic_time_for_default_observations(self):
        result = {self.peer: {"healthy": True, "metrics": self.frozen}}
        with patch.object(prober.time, "monotonic", side_effect=(400.0, 580.0)):
            self.state.step(result)
            self.assertFalse(self.flag.exists())
            self.state.step(result)
        self.assertTrue(self.flag.exists())

    def test_missing_metrics_are_healthy_until_stalled_and_cannot_clear_stall(self):
        self.tick(0, None)
        self.tick(180, None)
        self.assertFalse(self.flag.exists())
        self.assertEqual(self.state.good[self.peer], 2)
        self.tick(190)
        self.tick(370)
        self.assertTrue(self.flag.exists())

        for now in (375, 380, 480):
            self.tick(now, None)
        self.assertTrue(self.flag.exists())
        self.assertEqual(self.state.good[self.peer], 0)
        self.assertEqual(len(self.events("stall_detected")), 1)

    def test_idle_counter_advance_or_counter_reset_allow_undrain_after_healthy_ticks(self):
        recovery_samples = ((0.0, 100.0, 20.0), (2.0, 100.0, 21.0), (2.0, 1.0, 0.0))
        for sample in recovery_samples:
            with self.subTest(sample=sample):
                self.stall()
                self.tick(181, sample)
                self.assertTrue(self.flag.exists())
                self.tick(182, sample)
                self.assertFalse(self.flag.exists())
                self.assertNotIn(self.peer, self.state.mine)
                self.tick(183, (0.0, *sample[1:]))
        self.assertEqual(len(self.events("undrain")), len(recovery_samples))

    def test_health_failure_clears_stall_anchor_before_restart_recovery(self):
        self.stall()
        self.tick(190, None, healthy=False)
        self.tick(200)
        self.assertTrue(self.flag.exists())
        self.tick(205)
        self.assertFalse(self.flag.exists())
        self.assertEqual(len(self.events("stall_detected")), 1)
        self.tick(380)
        self.assertTrue(self.flag.exists())
        self.assertEqual(len(self.events("stall_detected")), 2)

    def test_manual_drain_is_untouched_during_stall_and_recovery(self):
        self.flag.write_bytes(b"operator maintenance\n")
        self.stall()
        self.assertNotIn(self.peer, self.state.mine)
        self.assertEqual(len(self.events("stall_detected")), 1)
        self.assertEqual(self.events("drain"), [])
        self.tick(181, (0.0, 100.0, 20.0))
        self.tick(182, (0.0, 100.0, 20.0))
        self.assertEqual(self.flag.read_bytes(), b"operator maintenance\n")
        self.assertEqual(list(self.directory.iterdir()), [self.flag])

    def test_recovery_does_not_unlink_replaced_inode_with_matching_sentinel(self):
        self.stall()
        replacement = self.directory / "replacement"
        replacement.write_bytes(b"prober-auto\n")
        replacement_inode = replacement.stat().st_ino
        replacement.replace(self.flag)
        self.tick(181, (0.0, 100.0, 20.0))
        self.tick(182, (0.0, 100.0, 20.0))
        self.assertEqual(self.flag.stat().st_ino, replacement_inode)
        self.assertNotIn(self.peer, self.state.mine)
        self.assertEqual(len(self.events("released")), 1)
        self.assertEqual(self.events("undrain"), [])

    def test_stall_detection_can_be_disabled_without_disabling_health_checks(self):
        with patch.object(prober, "STALL_SECONDS", 0.0):
            self.stall()
            self.assertFalse(self.flag.exists())
            self.state.step({self.peer: False}, now=181)
            self.assertFalse(self.flag.exists())
            self.state.step({self.peer: False}, now=182)
            self.assertTrue(self.flag.exists())
        self.assertEqual(self.events("stall_detected"), [])
        self.assertEqual(len(self.events("drain")), 1)


if __name__ == "__main__":
    unittest.main()
