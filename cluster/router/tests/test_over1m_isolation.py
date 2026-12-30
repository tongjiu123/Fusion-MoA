"""Offline tests for overlength rescue admission and isolated background routing."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from test_kv_pressure_upgrade import RouterConfigTestCase
from test_router_audit_fixes import make_handler, read_wire_response


D16 = {"openai_base": "http://idle/v1", "metrics_url": "http://idle/metrics", "model": "idle-model"}


def metrics(running=0, waiting=0, kv=None):
    return (f'vllm:num_requests_running{{engine="0"}} {running}\n'
            f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
            + (f'vllm:kv_cache_usage_perc {kv}\n' if kv is not None else "")).encode()


class ScavengerTests(RouterConfigTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {f"ROUTER_OVER1M_SCAVENGER_{k}": "" for k in ("BASE", "METRICS", "MODEL")})
        env.start()
        self.addCleanup(env.stop)
        self.cfg = self.make_config([{"name": name, "openai_base": f"http://{name}/v1"}
                                     for name in ("fast", "heavy1", "heavy2")])
        self.cfg.heavy_lane_peers = {"heavy1", "heavy2"}
        self.fast, self.h1, self.h2 = self.cfg.fusion_peers
        logs = patch.object(router, "log")
        self.log = logs.start()
        self.addCleanup(logs.stop)

    def configure(self, data=None):
        d16 = self.cfg.over1m_scavenger = router.Over1MScavenger(**D16)
        probe = patch.object(router.urllib.request, "urlopen", side_effect=lambda *a, **k: BytesIO(
            metrics() if data is None else data))
        self.urlopen = probe.start()
        self.addCleanup(probe.stop)
        return d16

    def handler(self, tier="green", tagged=True, model="example"):
        body = {"model": model, "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"moa": {"enabled": True}}, "moa": {"enabled": True},
                "max_tokens": 50, "tools": [{"type": "function"}],
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_object"}}
        request = json.dumps(body).encode()
        handler = make_handler(self.cfg, request)
        handler.headers = {"Content-Length": str(len(request))}
        if tagged:
            handler.headers.update({"X-Fusion-Traffic-Class": " OVER1M-BG ",
                                    "X-Fusion-Over1M-Tier": tier})
        handler._relay_fusion = Mock(return_value=(200, None))
        handler.try_primary = Mock(side_effect=AssertionError("background primary"))
        return handler

    def run_bg(self, tier="green"):
        handler = self.handler(tier)
        handler.route("openai", "/chat/completions")
        return handler

    def assert_shed(self, handler):
        status, data = read_wire_response(handler)
        self.assertEqual(status, 429)
        self.assertEqual(json.loads(data)["error"]["type"], "over1m_bg_shed")
        handler._relay_fusion.assert_not_called()

    def test_configuration_json_environment_and_defaults(self):
        self.assertIsNone(self.cfg.over1m_scavenger)
        with patch.dict(os.environ, {"ROUTER_OVER1M_SCAVENGER_" + suffix: D16[field]
                                     for suffix, field in (("BASE", "openai_base"), ("MODEL", "model"),
                                                           ("METRICS", "metrics_url"))}):
            d16 = self.make_config([]).over1m_scavenger
        self.assertEqual((d16.name, d16.model, d16.openai_base, d16.metrics_url),
                         ("d16", "idle-model", "http://idle/v1", "http://idle/metrics"))
        self.assertEqual((d16.max_running_green, d16.max_running_yellow, d16.max_kv_green, d16.max_kv_yellow),
                         (2, 4, 0.6, 0.7))
        custom = dict(D16, name="idle", max_running_green=1, max_running_yellow=3,
                      max_kv_green=0.45, max_kv_yellow=0.55)
        with patch.object(router.json, "load", return_value={
                "models": {}, "fusion": {"model": "local", "openai_base": "http://local/v1",
                                         "anthropic_base": "http://local", "over1m_scavenger": custom}}):
            d16 = self.make_config([]).over1m_scavenger
        for field, value in custom.items():
            self.assertEqual(getattr(d16, field), value)

    def test_on_demand_cache_failure_recovery_and_multi_series(self):
        d16 = self.configure()
        self.urlopen.assert_not_called()
        self.urlopen.side_effect = [TimeoutError, BytesIO(b"vllm:num_requests_running 0\n"),
                                    BytesIO(metrics("NaN")), BytesIO(metrics() + metrics(0, 1)),
                                    BytesIO(metrics(0, 0, 0.4))]
        with patch.object(router.time, "monotonic") as clock:
            for now in (0, 1.99, 2, 4, 6):
                clock.return_value = now
                self.assertFalse(d16.enter("yellow"))
            clock.return_value = 8
            self.assertTrue(d16.enter("green"))
            self.assertEqual(self.urlopen.call_count, 5)
            d16.leave()

    def test_d16_concurrent_caps_include_new_local_reservations(self):
        d16 = self.configure(metrics(1))
        with ThreadPoolExecutor(12) as pool:
            self.assertEqual(sum(pool.map(d16.enter, ["green"] * 24)), 1)
            self.assertEqual(sum(pool.map(d16.enter, ["yellow"] * 24)), 2)
        self.assertEqual(d16._inflight, 3)
        for _ in range(3):
            d16.leave()
        self.assertEqual(d16._inflight, 0)
        self.urlopen.assert_called_once()

    def test_d16_first_sanitized_without_affinity_or_primary(self):
        d16 = self.configure(metrics(1, 0, 0.59))
        for key in ("recall_peer", "remember_peer", "record_turn1_seed", "claim_turn1_seed", "peer_order"):
            setattr(self.cfg, key, Mock(side_effect=AssertionError(key)))
        handler = self.run_bg()
        self.assertEqual(handler.capture_info["fusion_peer"], "d16")
        self.assertEqual(handler.capture_info["traffic_class"], "over1m-bg")
        self.assertEqual(self.log.call_args.kwargs["fusion_peer"], "d16")
        self.assertEqual(self.log.call_args.kwargs["traffic_class"], "over1m-bg")
        base, path, body = handler._relay_fusion.call_args.args[:3]
        self.assertEqual((base, path, body["model"]), ("http://idle/v1", "/chat/completions", "idle-model"))
        self.assertFalse({"metadata", "moa"}.intersection(body))
        self.assertTrue({"chat_template_kwargs", "tools", "response_format", "max_tokens"} <= body.keys())
        self.assertEqual(d16._inflight, 0)

    def test_green_prefers_idle_heavy_at_d16_soft_limits(self):
        for data in (metrics(2), metrics(kv=0.60), metrics(waiting=1), metrics(kv="NaN"), b""):
            self.configure(data)
            self.h1.set_kv_usage(0.30)
            self.h2.set_kv_usage(0.10)
            handler = self.run_bg()
            self.assertEqual(handler.capture_info["fusion_peer"], "heavy2")
            body = handler._relay_fusion.call_args.args[2]
            self.assertFalse(body["metadata"]["moa"]["enabled"])
            self.assertFalse(body["moa"]["enabled"])
            self.assertEqual((self.h1._inflight, self.h2._inflight), (0, 0))
            self.assertFalse(self.cfg._affinity or self.cfg._turn1_seeds)

    def test_busy_or_high_kv_heavy_never_uses_fast_lane(self):
        self.h1.enter()
        self.h2.set_kv_usage(0.40)
        self.assert_shed(self.run_bg())
        self.configure(metrics(3, 0, 0.69))
        self.assertEqual(self.run_bg().capture_info["fusion_peer"], "d16")
        self.assertEqual(self.fast._inflight, 0)

    def test_concurrent_background_only_one_per_idle_heavy(self):
        self.h1.draining = lambda: True
        with ThreadPoolExecutor(8) as pool:
            peers = list(pool.map(self.cfg.reserve_over1m_bg, ["green"] * 24))
        self.assertEqual([p for p in peers if p], [self.h2])
        self.h2.leave()

    def test_idle_heavy_round_robin_and_atomic_recheck(self):
        peers = [self.run_bg().capture_info["fusion_peer"] for _ in range(4)]
        self.assertEqual(peers, ["heavy1", "heavy2"] * 2)
        self.h1.enter()
        self.h2.load_url = "http://heavy2/health"
        self.h2._load = 1
        with patch.object(self.cfg, "_over1m_loads", return_value=[(self.h1, 0, 0), (self.h2, 0, 0)]):
            self.assertIsNone(self.cfg.reserve_over1m_bg("green"))
        self.h1.leave()

    def test_empty_length_remains_billable_for_extraction_only(self):
        self.cfg.fusion_peers = [self.h1]
        obj = {"choices": [{"finish_reason": "length", "message": {"content": ""}}],
               "usage": {"prompt_tokens": 8, "completion_tokens": 3}}
        for tagged, expected in ((True, 200), (False, 400)):
            handler = self.handler(tagged=tagged, model=self.cfg.fusion_model)
            del handler._relay_fusion
            response = BytesIO(json.dumps(obj).encode())
            response.status = 200
            response.getheader = {"Content-Type": "application/json"}.get
            conn = Mock()
            conn.getresponse.return_value = response
            with patch.object(router, "connect", return_value=(conn, "/v1/chat/completions")):
                handler.route("openai", "/chat/completions")
            status, raw = read_wire_response(handler)
            self.assertEqual(status, expected)
            if tagged:
                self.assertEqual(json.loads(raw)["usage"], dict(obj["usage"], prompt_tokens_details={"cached_tokens": 0}))

    def test_upstream_429_preserved_only_for_background(self):
        self.cfg.fusion_peers = [self.h1]
        for tagged, expected in ((True, 429), (False, 400)):
            handler = self.handler(tagged=tagged, model=self.cfg.fusion_model)
            del handler._relay_fusion
            response = BytesIO(b"{}")
            response.status = 429
            response.getheader = {"Content-Type": "application/json"}.get
            conn = Mock()
            conn.getresponse.return_value = response
            with patch.object(router, "connect", return_value=(conn, "/v1/chat/completions")):
                handler.route("openai", "/chat/completions")
            self.assertEqual(read_wire_response(handler)[0], expected)
            if tagged:
                self.assertEqual(conn.request.call_count, 1)

    def test_effective_yellow_never_admits_heavy_or_overloaded_d16(self):
        for pool, req in (("yellow", "green"), ("green", " YELLOW ")):
            self.cfg.over1m_pool_tier = Mock(return_value=pool)
            self.configure(metrics(3, 0, 0.69))
            self.assertEqual(self.run_bg(req).capture_info["fusion_peer"], "d16")
            for data in (metrics(4), metrics(kv=0.70), metrics(waiting=1), b""):
                self.configure(data)
                self.assert_shed(self.run_bg(req))

    def test_red_no_probe_and_no_backend_even_for_yellow(self):
        self.configure()
        self.cfg.over1m_pool_tier = Mock(return_value="red")
        self.assert_shed(self.run_bg("yellow"))
        self.urlopen.assert_not_called()

    def test_failed_relay_always_releases(self):
        for peer in (self.h1, self.configure()):
            self.cfg.over1m_scavenger = None if peer is self.h1 else peer
            handler = self.handler()
            def fail(*args, **kwargs):
                self.assertEqual(peer._inflight, 1)
                raise OSError
            handler._relay_fusion.side_effect = fail
            with self.assertRaises(OSError):
                handler.route("openai", "/chat/completions")
            self.assertEqual(peer._inflight, 0)
            handler._relay_fusion.assert_called_once()

    def test_foreground_uses_affinity_and_never_probes_d16(self):
        self.configure()
        self.cfg.over1m_pool_tier = Mock(side_effect=AssertionError("foreground tier probe"))
        for protocol, path in (("openai", "/chat/completions"), ("anthropic", "/messages")):
            self.cfg._affinity.clear()
            handler = self.handler(tagged=False, model=self.cfg.fusion_model)
            handler.route(protocol, path)
            handler._relay_fusion.assert_called_once()
            self.assertTrue(self.cfg._affinity)
        self.urlopen.assert_not_called()

    def test_auth_and_loopback_restrictions(self):
        self.configure()
        handler = self.handler()
        handler.authorized = lambda: False
        handler.route("openai", "/chat/completions")
        self.assertEqual(handler.capture_info["route"], "rejected")
        handler = self.handler()
        handler.client_address = ("192.0.2.1", 1234)
        handler.route("openai", "/chat/completions")
        self.assert_shed(handler)
        self.urlopen.assert_not_called()


class WatermarkTests(RouterConfigTestCase):
    def setUp(self):
        self.cfg = self.make_config([{"name": "fast"}, {"name": "heavy"}])
        self.fast, self.heavy = self.cfg.fusion_peers
        self.cfg.heavy_lane_peers = {"heavy"}

    def test_active_boundaries_local_bursts_queue_and_kv(self):
        for p in self.cfg.fusion_peers:
            p._health = dict(active=0, queued=0, max_active=10)
        for n, color in ((3, "green"), (4, "yellow"), (7, "yellow"), (8, "red")):
            self.heavy._inflight = n
            self.assertEqual(self.cfg.over1m_pool_tier(), color)
        self.heavy._inflight = 0
        self.fast._health["queued"] = 1
        self.assertEqual(self.cfg.over1m_pool_tier(), "red")
        self.fast._health["queued"] = 0
        self.fast.set_kv_usage(.99)
        for kv, color in ((.499, "green"), (.50, "yellow"), (.699, "yellow"), (.70, "red")):
            self.heavy.set_kv_usage(kv)
            self.assertEqual(self.cfg.over1m_pool_tier(), color)

    def test_cold_parallel_refresh_and_cached_snapshot(self):
        import threading
        barrier = threading.Barrier(2)
        def read():
            barrier.wait(3)
            return dict(active=3, queued=0, max_active=20), 3
        for p in self.cfg.fusion_peers:
            p.load_url = "http://mock"
            p._fetch_remote_load = Mock(side_effect=read)
        self.assertEqual(self.cfg.over1m_pool_tier(), "green")
        self.fast.enter()
        self.fast.enter()
        self.fast.enter()
        self.fast.enter()
        self.assertEqual(self.cfg.over1m_pool_tier(), "yellow")
        for p in self.cfg.fusion_peers:
            p._fetch_remote_load.assert_called_once()

    def test_drains_partial_failure_fallback_capacity_and_unreadable_pool(self):
        self.assertEqual(self.cfg.over1m_pool_tier(), "green")
        self.fast.load_url = "http://mock"
        self.fast._remote_load = Mock(return_value=None)
        self.assertEqual(self.cfg.over1m_pool_tier(), "red")
        self.heavy.load_url = "http://mock"
        self.heavy._remote_load = Mock(return_value=9)
        self.assertEqual(self.cfg.over1m_pool_tier(), "red")
        self.heavy._remote_load.return_value = 4
        self.assertEqual(self.cfg.over1m_pool_tier(), "yellow")
        self.heavy.set_kv_usage(.9)
        self.heavy.draining = lambda: True
        self.fast._remote_load.return_value = 0
        self.assertEqual(self.cfg.over1m_pool_tier(), "green")
        self.fast.draining = lambda: True
        self.assertEqual(self.cfg.over1m_pool_tier(), "red")


class TierGateTests(unittest.TestCase):
    def setUp(self):
        from test_over1m_canary import RescueGateTests
        self.gate = RescueGateTests()
        self.gate.setUp()
        self.addCleanup(self.gate.doCleanups)
        logging = patch.object(router, "log")
        self.log = logging.start()
        self.addCleanup(logging.stop)
        self.tier = self.gate.h.config.over1m_pool_tier

    def test_red_before_slot_or_socket_and_disabled_before_load(self):
        self.tier.return_value = "red"
        self.assertFalse(self.gate.attempt(b"off"))
        self.tier.assert_not_called()
        with patch.object(router, "_RESCUE_LOCK", None):
            self.assertFalse(self.gate.attempt())
        self.gate.client.assert_not_called()
        info = self.log.call_args.kwargs
        self.assertEqual((info["pool_tier"], info["outcome"], info["status"]),
                         ("red", "pool_busy_shed", 400))

    def test_yellow_cap_includes_active_green_and_releases_after_failure(self):
        import threading
        ready, release = threading.Barrier(3), threading.Event()
        def hold():
            ready.wait(3)
            release.wait(3)
            raise ConnectionRefusedError
        self.gate.conn.getresponse.side_effect = hold
        with ThreadPoolExecutor(max_workers=2) as pool, patch("builtins.open", lambda *a: BytesIO(b"auto")):
            args = (self.gate.path, self.gate.raw, "test", False, self.gate.count)
            active = [pool.submit(self.gate.h._rescue_overflow, *args) for _ in range(2)]
            try:
                ready.wait(3)
                self.tier.return_value = "yellow"
                self.assertFalse(self.gate.h._rescue_overflow(*args))
                self.assertEqual(self.log.call_args.kwargs["outcome"], "busy")
                self.assertEqual(self.gate.client.call_count, 2)
            finally:
                release.set()
            for job in active:
                self.assertFalse(job.result())
        self.gate.conn.getresponse.side_effect = None
        strategy = "universal-rlm-fallback-mr"
        self.gate.r.getheaders.return_value = [("X-Fusion-Over1M-Strategy", strategy)]
        self.assertTrue(self.gate.attempt())
        self.assertEqual(self.gate.conn.request.call_args.args[3]["X-Fusion-Over1M-Tier"], "yellow")
        self.assertEqual(self.log.call_args.kwargs["strategy"], strategy)
        self.assertEqual(router._RESCUE_ACTIVE, 0)
