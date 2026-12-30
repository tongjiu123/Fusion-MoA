from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import URLError

from cluster.router import backup_router as router


HERE = Path(__file__).resolve().parents[1]
METRIC = "vllm:kv_cache_usage_perc"
# vLLM 0.32 exposes this gauge with model_name and engine labels.
VLLM_METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="qwen4-35b-a3b-w8a8-mm-1m"} 16.0

# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4-35b-a3b-w8a8-mm-1m"} 0.842
vllm:kv_cache_usage_perc{engine="1",model_name="qwen4-35b-a3b-w8a8-mm-1m"} 0.32
"""


class KvParserTests(unittest.TestCase):
    def test_uses_highest_engine_usage(self):
        self.assertEqual(router._parse_vllm_kv_usage(VLLM_METRICS), 0.842)
        extra_series = f'{METRIC}{{engine="2",model_name="test model"}} 9.7e-1\n'
        self.assertEqual(router._parse_vllm_kv_usage(VLLM_METRICS + extra_series), 0.97)

    def test_bare_sample_and_optional_timestamp(self):
        for sample, expected in [("0.5", 0.5), ("0.0", 0.0), ("0.75 1796000000000", 0.75)]:
            with self.subTest(sample=sample):
                self.assertEqual(router._parse_vllm_kv_usage(f"{METRIC}\t{sample}\n"), expected)

    def test_ignores_comments_and_similar_metric_names(self):
        other = f"\n# HELP {METRIC} 0.99\n# TYPE {METRIC} gauge\n{METRIC}_something 1.0\n"
        self.assertIsNone(router._parse_vllm_kv_usage(other))
        self.assertEqual(router._parse_vllm_kv_usage(other + f"{METRIC} 0.25\n"), 0.25)

    def test_rejects_invalid_samples_without_discarding_valid_series(self):
        for sample in ("NaN", "+Inf", "-Inf", "1e999", "-0.001", "2.0001", "abc", ""):
            with self.subTest(sample=sample):
                invalid = f'{METRIC}{{engine="9"}} {sample}\n'
                self.assertIsNone(router._parse_vllm_kv_usage(invalid))
                self.assertEqual(router._parse_vllm_kv_usage(VLLM_METRICS + invalid), 0.842)
        self.assertIsNone(router._parse_vllm_kv_usage(f'{METRIC}{{engine="0" 0.8\n'))

    def test_clamps_above_one(self):
        self.assertEqual(router._parse_vllm_kv_usage(f"{METRIC} 1.0002\n"), 1.0)
        self.assertEqual(router._parse_vllm_kv_usage(f"{METRIC} 2.0\n"), 1.0)


class KvPenaltyTests(unittest.TestCase):
    @patch.multiple(router, KV_PRESSURE_THRESHOLD=0.70, KV_PRESSURE_MAX_PENALTY=12.0)
    def test_default_boundaries_and_cap(self):
        for usage, expected in ((None, 0), (0.0, 0), (0.70, 0), (0.85, 6), (1.0, 12), (1.1, 12)):
            with self.subTest(usage=usage):
                self.assertAlmostEqual(router.kv_pressure_penalty(usage), expected)

    @patch.multiple(router, KV_PRESSURE_THRESHOLD=0.50, KV_PRESSURE_MAX_PENALTY=20.0)
    def test_runtime_defaults_and_explicit_overrides(self):
        self.assertEqual(router.kv_pressure_penalty(0.75), 10.0)
        self.assertEqual(router.kv_pressure_penalty(0.75, max_penalty=4.0), 2.0)
        self.assertEqual(router.kv_pressure_penalty(0.99, max_penalty=0.0), 0.0)
        self.assertEqual(router.kv_pressure_penalty(1.0, threshold=1.0), 0.0)

    def test_environment_defaults_and_overrides(self):
        settings = {
            "AFFINITY_QUEUE_LEAD": (5.0, "9"),
            "AFFINITY_QUEUE_LEAD_HEAVY": (6.0, "16"),
            "AFFINITY_HEAVY_BYTES": (128 * 1024, "262144"),
            "KV_METRICS_TTL_SECONDS": (2.0, "3"),
            "KV_METRICS_STALE_MAX_SECONDS": (15.0, "20"),
            "KV_METRICS_TIMEOUT_SECONDS": (0.8, "1.5"),
            "KV_PRESSURE_THRESHOLD": (0.70, "0.60"),
            "KV_PRESSURE_MAX_PENALTY": (12.0, "0"),
        }
        env = os.environ.copy()
        for name in settings:
            env.pop("ROUTER_" + name, None)
        overrides = {"ROUTER_" + name: override for name, (_, override) in settings.items()}
        command = [
            sys.executable, "-c",
            "import json, sys, backup_router as r; "
            "print(json.dumps([getattr(r, name) for name in sys.argv[1:]]))",
            *settings,
        ]
        defaults = subprocess.check_output(command, cwd=HERE, env=env, timeout=5)
        self.assertEqual(json.loads(defaults), [default for default, _ in settings.values()])
        configured = subprocess.check_output(command, cwd=HERE, env={**env, **overrides}, timeout=5)
        self.assertEqual(json.loads(configured), [float(value) for value in overrides.values()])


class KvPeerTests(unittest.TestCase):
    def setUp(self):
        self.peer = router.Peer("engine", "http://openai/v1", "http://anthropic/v1",
                                metrics_url="http://engine/metrics")

    @patch.object(router, "KV_METRICS_STALE_MAX_SECONDS", 15.0)
    def test_expires_using_last_success_timestamp(self):
        self.assertIsNone(self.peer.kv_usage(now=100.0))
        self.peer.set_kv_usage(0.84, now=100.0)
        self.peer.set_kv_usage(None, now=114.0)
        self.assertEqual(self.peer.kv_usage(now=115.0), 0.84)
        self.assertIsNone(self.peer.kv_usage(now=115.001))
        self.assertEqual(self.peer.kv_pressure_penalty(now=116.0), 0.0)

    @patch.multiple(router, KV_METRICS_STALE_MAX_SECONDS=15.0, KV_METRICS_TIMEOUT_SECONDS=0.8)
    def test_refresh_caps_read_and_preserves_last_good_reading_on_error(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = VLLM_METRICS.encode("utf-8")
        with patch.object(router.urllib.request, "urlopen", return_value=response) as urlopen:
            with patch.object(router.time, "monotonic", return_value=100.0):
                self.peer.refresh_kv_usage()
            urlopen.assert_called_once_with(self.peer.metrics_url, timeout=0.8)
            response.__enter__.return_value.read.assert_called_once_with(512 * 1024)
            self.assertEqual(self.peer.kv_usage(now=100.0), 0.842)

            with patch.object(router.time, "monotonic", return_value=105.0):
                response.__enter__.return_value.read.return_value = b"not a gauge"
                self.peer.refresh_kv_usage()
                urlopen.side_effect = URLError("scrape unavailable")
                self.peer.refresh_kv_usage()
            self.assertEqual(self.peer.kv_usage(now=115.0), 0.842)
            self.assertIsNone(self.peer.kv_usage(now=115.001))

    def test_peer_without_metrics_never_scrapes(self):
        peer = router.Peer("legacy", "http://openai/v1", "http://anthropic/v1", None, None)
        with patch.object(router.urllib.request, "urlopen") as urlopen:
            self.assertIsNone(peer.refresh_kv_usage())
        urlopen.assert_not_called()


class RouterConfigTestCase(unittest.TestCase):
    def make_config(self, peers):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "router.json"
        path.write_text(json.dumps({
            "fusion": {
                "openai_base": "http://gateway/v1",
                "anthropic_base": "http://bridge/v1",
                "model": "example-fusion-general",
                "peers": peers,
                "heavy_lane_peers": [],
            },
            "models": {"example": {"family": "example", "primary": {"base_url": "http://primary/v1"}}},
        }), encoding="utf-8")
        with patch.dict(os.environ, {"ROUTER_HEAVY_LANE_PEERS": ""}):
            return router.Config(path)


class KvRoutingTests(RouterConfigTestCase):
    def setUp(self):
        self.config = self.make_config([
            {"name": "pressured", "metrics_url": "http://engine-1/metrics"},
            {"name": "unpressured", "metrics_url": "http://engine-2/metrics"},
        ])
        self.pressured, self.unpressured = self.config.fusion_peers
        self.pressured._remote_load = Mock(return_value=2.0)
        self.unpressured._remote_load = Mock(return_value=4.0)

    @patch.multiple(router, AFFINITY_QUEUE_LEAD=8.0, KV_PRESSURE_THRESHOLD=0.70,
                    KV_PRESSURE_MAX_PENALTY=12.0, KV_METRICS_STALE_MAX_SECONDS=15.0)
    def test_new_request_uses_pressure_and_sticky_escape_uses_raw_depth(self):
        peers, loads = self.config.peer_order("before-metrics")
        self.assertEqual((peers, loads), ([self.pressured, self.unpressured], [2.0, 4.0]))

        self.pressured.set_kv_usage(0.84)
        self.unpressured.set_kv_usage(0.20)
        raw_loads = {}
        with patch.object(router.urllib.request, "urlopen") as urlopen:
            peers, loads = self.config.peer_order("new", raw_loads=raw_loads)
        urlopen.assert_not_called()
        self.assertEqual((peers, loads), ([self.unpressured, self.pressured], [4.0, 2.0]))
        self.assertEqual(raw_loads, {"pressured": 2.0, "unpressured": 4.0})

        self.config.remember_peer("warm", "pressured")
        peers, loads = self.config.peer_order("warm")
        self.assertEqual((peers, loads), ([self.pressured, self.unpressured], [2.0, 4.0]))
        # The penalized score is now over the lead. The real queue only leads by six.
        self.pressured._remote_load.return_value = 10.0
        peers, loads = self.config.peer_order("warm")
        self.assertEqual((peers, loads), ([self.pressured, self.unpressured], [10.0, 4.0]))
        self.pressured._remote_load.return_value = 13.0
        self.assertIs(self.config.peer_order("warm")[0][0], self.unpressured)

    @patch.multiple(router, AFFINITY_QUEUE_LEAD=8.0, AFFINITY_QUEUE_LEAD_HEAVY=18.0,
                    AFFINITY_HEAVY_BYTES=128 * 1024)
    def test_heavy_lead_at_byte_boundary(self):
        for request_bytes, lead, expected in (
                (128 * 1024 - 1, 16, self.unpressured),
                (128 * 1024, 16, self.pressured),
                (128 * 1024, 18, self.pressured),
                (128 * 1024, 19, self.unpressured)):
            with self.subTest(request_bytes=request_bytes, lead=lead):
                self.pressured._remote_load.return_value = 4.0 + lead
                self.config.remember_peer("warm", "pressured")
                peers, _ = self.config.peer_order("warm", request_bytes=request_bytes)
                self.assertIs(peers[0], expected)

    @patch.object(router, "KV_METRICS_STALE_MAX_SECONDS", 15.0)
    def test_fusion_capture_rounds_only_available_readings(self):
        handler = object.__new__(router.Handler)
        handler.config = self.config
        handler.capture = None
        handler.watch_caller = Mock()
        handler._caller_gone = Mock(return_value=False)
        handler._relay_fusion = Mock(return_value=(200, "ok"))
        for usage in (None, 0.842164):
            with self.subTest(usage=usage):
                handler.capture_info = {}
                self.pressured.set_kv_usage(usage)
                result = handler.relay_fusion("/messages", {}, "example", "example", False, True)
                self.assertEqual(result, (200, "ok"))
                if usage is None:
                    self.assertNotIn("peer_kv_usage", handler.capture_info)
                else:
                    self.assertEqual(handler.capture_info["peer_kv_usage"], {"pressured": 0.8422})

    @patch.object(router, "KV_METRICS_STALE_MAX_SECONDS", 15.0)
    def test_health_preserves_fields_and_counts_only_fresh_readings(self):
        handler = object.__new__(router.Handler)
        handler.path = "/health"
        handler.config = self.config
        handler.probe = Mock(side_effect=["up", "down"])
        handler.send_json = Mock()
        self.pressured.set_kv_usage(0.0, now=100.0)
        self.unpressured.set_kv_usage(0.8, now=80.0)
        with patch.object(router.time, "monotonic", return_value=100.0):
            with patch.object(router, "read_thinking_policy", return_value="passthrough"):
                with patch.object(router.urllib.request, "urlopen") as urlopen:
                    handler.do_GET()
        urlopen.assert_not_called()
        handler.send_json.assert_called_once_with(503, {
            "status": "unreachable: anthropic",
            "openai": "up",
            "anthropic": "down",
            "thinking_policy": "passthrough",
            "fusion_model": "example-fusion-general",
            "models": {
                "example": {"family": "example", "primary": True},
                "example-fusion-general": {"family": "fusion", "primary": False},
            },
            "kv_poller_peers": 1,
        })


class KvPollerTests(RouterConfigTestCase):
    def test_poll_once_only_scrapes_configured_targets(self):
        config = self.make_config([
            {"name": "target", "metrics_url": "http://engine/metrics"},
            {"name": "legacy"},
        ])
        target, legacy = config.fusion_peers
        with patch.object(target, "refresh_kv_usage") as refresh_target:
            with patch.object(legacy, "refresh_kv_usage") as refresh_legacy:
                config.poll_kv_metrics_once()
        refresh_target.assert_called_once_with()
        refresh_legacy.assert_not_called()

    def test_poller_stays_off_without_targets_or_positive_interval(self):
        without_target = self.make_config([{"name": "engine"}])
        self.addCleanup(without_target.stop_kv_metrics_poller)
        with patch.object(router, "KV_METRICS_TTL_SECONDS", 2.0):
            without_target.start_kv_metrics_poller()
            self.assertIsNone(without_target._kv_poller_thread)
        with_target = self.make_config([{"name": "engine", "metrics_url": "http://engine/metrics"}])
        self.addCleanup(with_target.stop_kv_metrics_poller)
        with patch.object(router, "KV_METRICS_TTL_SECONDS", 0):
            with_target.start_kv_metrics_poller()
            self.assertIsNone(with_target._kv_poller_thread)

    @patch.object(router, "KV_METRICS_TTL_SECONDS", 0.01)
    def test_poller_reuses_its_workers_and_can_restart_after_stop(self):
        config = self.make_config([{"name": "engine", "metrics_url": "http://engine/metrics"}])
        self.addCleanup(config.stop_kv_metrics_poller)
        workers = Queue()
        with patch.object(config.fusion_peers[0], "refresh_kv_usage",
                          side_effect=lambda: workers.put(threading.current_thread())):
            config.start_kv_metrics_poller()
            first_poller = config._kv_poller_thread
            worker = workers.get(timeout=2)
            self.assertIs(workers.get(timeout=2), worker)
            config.stop_kv_metrics_poller()
            self.assertFalse(first_poller.is_alive())
            self.assertFalse(worker.is_alive())

            workers = Queue()
            config.start_kv_metrics_poller()
            self.assertIsNot(config._kv_poller_thread, first_poller)
            self.assertIsNot(workers.get(timeout=2), worker)
            config.stop_kv_metrics_poller()

    @patch.dict(os.environ, {"no_proxy": "127.0.0.1"})
    @patch.multiple(router, KV_METRICS_TTL_SECONDS=60.0, KV_METRICS_TIMEOUT_SECONDS=1.0,
                    KV_METRICS_STALE_MAX_SECONDS=15.0)
    def test_background_http_scrapes_healthy_peer_while_another_times_out(self):
        slow_started = threading.Event()
        slow_finished = threading.Event()
        release_slow_handler = threading.Event()
        healthy_recorded = threading.Event()
        scrapes_overlapped = threading.Event()

        class MetricsHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/slow/metrics":
                    slow_started.set()
                    release_slow_handler.wait(5)
                    return
                if self.path != "/healthy/metrics":
                    self.send_error(404)
                    return
                if not slow_started.wait(3):
                    return
                payload = VLLM_METRICS.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), MetricsHandler)
        self.addCleanup(server.server_close)
        server_thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        server_thread.start()
        self.addCleanup(server_thread.join, 2)
        self.addCleanup(server.shutdown)
        self.addCleanup(release_slow_handler.set)

        root = f"http://127.0.0.1:{server.server_port}"
        config = self.make_config([
            {"name": "slow", "metrics_url": root + "/slow/metrics"},
            {"name": "healthy", "metrics_url": root + "/healthy/metrics"},
            {"name": "legacy"},
        ])
        self.addCleanup(config.stop_kv_metrics_poller)
        slow, healthy, legacy = config.fusion_peers
        self.assertIsNone(config._kv_poller_thread)
        self.assertFalse(slow_started.is_set())
        scrape_slow = slow.refresh_kv_usage
        store_healthy = healthy.set_kv_usage

        def mark_slow_finished():
            try:
                scrape_slow()
            finally:
                slow_finished.set()

        def mark_healthy_recorded(value):
            store_healthy(value)
            if not slow_finished.is_set():
                scrapes_overlapped.set()
            healthy_recorded.set()

        with patch.object(slow, "refresh_kv_usage", side_effect=mark_slow_finished):
            with patch.object(healthy, "set_kv_usage", side_effect=mark_healthy_recorded):
                config.start_kv_metrics_poller()
                poller = config._kv_poller_thread
                self.assertTrue(poller.daemon)
                self.assertEqual(poller.name, "kv-metrics-poller")
                config.start_kv_metrics_poller()
                self.assertIs(config._kv_poller_thread, poller)
                self.assertTrue(healthy_recorded.wait(3), "healthy scrape did not complete")
                self.assertTrue(scrapes_overlapped.is_set(), "scrapes did not overlap")
                self.assertEqual(healthy.kv_usage(), 0.842)
                self.assertTrue(slow_finished.wait(3), "slow scrape did not time out")
                self.assertIsNone(slow.kv_usage())
                self.assertIsNone(legacy.kv_usage())
                config.stop_kv_metrics_poller()
                self.assertFalse(poller.is_alive())


class TemplateConfigTests(unittest.TestCase):
    def test_shared_anthropic_bridge_and_exact_engine_metrics(self):
        path = HERE / "backup_router.template.json"
        fusion = json.loads(path.read_text(encoding="utf-8"))["fusion"]
        peers = fusion["peers"]
        expected = {f"{name}-{lane}": f"http://{host}:{port}/metrics"
                    for name, host in (("node1", "127.0.0.1"), ("node2", "198.51.100.12"))
                    for lane, port in (("a", 19390), ("b", 19400))}
        self.assertEqual(len(peers), 4)
        self.assertEqual({p["name"]: p["metrics_url"] for p in peers}, expected)
        self.assertEqual({p["anthropic_base"] for p in peers}, {"http://127.0.0.1:19037/v1"})
        self.assertEqual(fusion["heavy_lane_peers"], ["node1-b", "node2-b"])


if __name__ == "__main__":
    unittest.main()
