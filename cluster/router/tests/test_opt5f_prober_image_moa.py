from collections import OrderedDict
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from cluster.ops.dashboard import agg as dashboard_agg
from cluster.router import backup_router as router
from cluster.router import remote_engine_prober as prober
from test_router_audit_fixes import dns_answer, image_address
from test_shim_delivered_499 import running


HERE = Path(__file__).resolve().parents[1]
FAST_PEER = "node1-a"
HEAVY_PEER = "node1-b"
PNG = b"\x89PNG\r\n\x1a\n"
DATA_URL = "data:image/png;base64,iVBORw0KGgo="


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


class ProberSingleConcurrencyTests(unittest.TestCase):
    def thresholds(self, **overrides):
        code = """
import json
import remote_engine_prober as prober
state = prober.Prober(peers={})
print(json.dumps([[state._stall_threshold(peer, running) for running in range(1, 6)]
                  for peer in ('node1-a', 'node1-b')]))
"""
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("PROBER_")}
        env.update(overrides)
        output = subprocess.check_output([sys.executable, "-c", code], cwd=HERE, env=env, timeout=5)
        return json.loads(output)

    def test_default_thresholds_for_fast_and_heavy_lanes(self):
        self.assertEqual(self.thresholds(), [[450.0, 240.0, 240.0, 120.0, 120.0],
                                             [450.0, 300.0, 300.0, 300.0, 240.0]])

    def test_environment_overrides_and_disables_single_tier(self):
        fast, heavy = self.thresholds(PROBER_STALL_SECONDS_SINGLE_CONCURRENCY="505.5",
                                      PROBER_STALL_SINGLE_CONCURRENCY_MAX="2")
        self.assertEqual(fast[:3], [505.5, 505.5, 240.0])
        self.assertEqual(heavy[:3], [505.5, 505.5, 300.0])
        for name in ("PROBER_STALL_SINGLE_CONCURRENCY_MAX",
                     "PROBER_STALL_SECONDS_SINGLE_CONCURRENCY"):
            with self.subTest(disabled_by=name):
                fast, heavy = self.thresholds(**{name: "0"})
                self.assertEqual((fast[0], heavy[0]), (240.0, 300.0))

    def test_quiet_single_concurrency_prefill_drains_at_450_seconds(self):
        peers = {name: ("worker.test", 19390) for name in (FAST_PEER, HEAVY_PEER)}
        frozen = {name: {"healthy": True, "metrics": (1, 0.0, 0.0)} for name in peers}
        with tempfile.TemporaryDirectory() as directory, \
                patch.multiple(prober, HEAVY_PEERS={HEAVY_PEER}, STALL_SECONDS=120.0,
                               STALL_LOW_CONCURRENCY_MAX=3, STALL_SECONDS_LOW_CONCURRENCY=240.0,
                               STALL_HEAVY_CONCURRENCY_MAX=4, STALL_SECONDS_HEAVY=300.0,
                               STALL_SINGLE_CONCURRENCY_MAX=1, STALL_SECONDS_SINGLE_CONCURRENCY=450.0), \
                patch.object(prober, "say") as say:
            state = prober.Prober(directory, peers)
            for now in (0.0, 410.0, 449.99):
                state.step(frozen, now=now)
                self.assertEqual(list(Path(directory).glob("DRAIN-*")), [])
            say.assert_not_called()
            state.step(frozen, now=450.0)
            for name in peers:
                self.assertEqual(Path(directory, "DRAIN-" + name).read_text(), prober.PROBER_SENTINEL)
            stall_events = [call.kwargs for call in say.call_args_list
                            if call.args == ("stall_detected",)]
            self.assertEqual([(event["peer"], event["running"], event["stalled_seconds"])
                              for event in stall_events],
                             [(FAST_PEER, 1, 450.0), (HEAVY_PEER, 1, 450.0)])

    def test_start_event_reports_single_concurrency_threshold_and_limit(self):
        for limit, seconds, expected in ((1, 450.0, 450.0), (2, 100.0, 350.0), (0, 450.0, 350.0)):
            with self.subTest(limit=limit, seconds=seconds), \
                    patch.multiple(prober, STALL_SECONDS=350.0, STALL_SECONDS_LOW_CONCURRENCY=240.0,
                                   STALL_SECONDS_SINGLE_CONCURRENCY=seconds,
                                   STALL_SINGLE_CONCURRENCY_MAX=limit), \
                    patch.object(prober, "Prober", return_value=Mock(peers={})), \
                    patch.object(prober, "probe_all", side_effect=KeyboardInterrupt), \
                    patch.object(prober, "say") as say:
                with self.assertRaises(KeyboardInterrupt):
                    prober.main()
                self.assertEqual(say.call_args.args, ("start",))
                self.assertEqual(say.call_args.kwargs["stall_threshold_single_concurrency"], expected)
                self.assertEqual(say.call_args.kwargs["stall_single_concurrency_max"], limit)


@patch.object(router, "ipaddress", SimpleNamespace(ip_address=image_address))
class RemoteImageTests(unittest.TestCase):
    def setUp(self):
        self.neg_cache = OrderedDict()
        self.log = Mock()
        self.slots = threading.BoundedSemaphore(2)
        settings = patch.multiple(
            router, IMAGE_CACHE=OrderedDict(), IMAGE_CACHE_TTL_SECONDS=30.0,
            IMAGE_CACHE_MAX_BYTES=1024, IMAGE_CACHE_MAX_ENTRIES=8,
            IMAGE_NEG_CACHE=self.neg_cache, IMAGE_NEG_CACHE_TTL_SECONDS=90.0,
            IMAGE_NEG_CACHE_MAX_ENTRIES=2, IMAGE_FETCH_PER_URL_TIMEOUT_SECONDS=1.0,
            IMAGE_FETCH_REQUEST_BUDGET_SECONDS=3.0, _image_fetch_slots=self.slots,
            log=self.log,
        )
        settings.start()
        self.addCleanup(settings.stop)

    @staticmethod
    def transport(status=b"200 OK", body=PNG):
        tcp = Mock()
        tcp.makefile.return_value = BytesIO(
            b"HTTP/1.1 " + status + b"\r\nContent-Length: %d\r\n\r\n" % len(body) + body
        )
        return tcp

    def test_per_url_timeout_interrupts_socket_and_leaves_budget_for_next_url(self):
        slow, fast = "http://slow.test/image.png", "http://fast.test/image.png"
        messages = [{"content": [image_part(slow), image_part(fast)]}]
        waiting, shutdown, closed = threading.Event(), threading.Event(), threading.Event()
        tcp = Mock()
        tcp.shutdown.side_effect = lambda how: shutdown.set()
        tcp.close.side_effect = closed.set

        def read_headers(*args, **kwargs):
            waiting.set()
            shutdown.wait(5)
            raise OSError("test socket interrupted")

        tcp.makefile.side_effect = read_headers
        with patch.object(router, "IMAGE_FETCH_PER_URL_TIMEOUT_SECONDS", 0.25), \
                patch.object(router.socket, "socket", side_effect=[tcp, self.transport()]) as sockets, \
                patch.object(router.socket, "getaddrinfo", return_value=[dns_answer("192.0.2.8")]) as dns:
            started = time.monotonic()
            try:
                self.assertEqual(router.inline_images(messages), 1)
                self.assertTrue(waiting.is_set())
                tcp.shutdown.assert_called_once_with(socket.SHUT_RDWR)
                self.assertLess(time.monotonic() - started, router.IMAGE_FETCH_REQUEST_BUDGET_SECONDS)
                self.assertEqual(messages[0]["content"], [image_part(slow), image_part(DATA_URL)])
                self.assertIn(slow, self.neg_cache)
                self.assertIsNone(router.fetch_image(slow))
                self.assertEqual((dns.call_count, sockets.call_count), (2, 2))
            finally:
                shutdown.set()
                if waiting.is_set():
                    self.assertTrue(closed.wait(1))

    def test_negative_cache_retries_after_ttl_and_recovers(self):
        url = "http://images.test/image.png"
        address = [dns_answer("192.0.2.8")]
        for error, lookup, replies in (
            ("dns", [socket.gaierror("unavailable"), address], [self.transport()]),
            ("http", [address, address], [self.transport(b"404 Not Found"), self.transport()]),
            ("magic", [address, address], [self.transport(body=b"not an image"), self.transport()]),
        ):
            with self.subTest(error=error):
                self.neg_cache.clear()
                router.IMAGE_CACHE.clear()
                now = [100.0]
                with patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                        patch.object(router.socket, "getaddrinfo", side_effect=lookup) as dns, \
                        patch.object(router.socket, "socket", side_effect=replies) as sockets:
                    self.assertIsNone(router.fetch_image(url))
                    self.assertEqual(self.neg_cache[url], 190.0)
                    first_connections = sockets.call_count
                    now[0] = 189.99
                    self.assertIsNone(router.fetch_image(url))
                    self.assertEqual((dns.call_count, sockets.call_count), (1, first_connections))
                    now[0] = 190.0
                    self.assertEqual(router.fetch_image(url), DATA_URL)
                    self.assertNotIn(url, self.neg_cache)
                    self.assertEqual(router.fetch_image(url), DATA_URL)
                    self.assertEqual((dns.call_count, sockets.call_count), (2, first_connections + 1))

    def test_negative_cache_evicts_least_recently_used_entry(self):
        a, b, c = ("http://images.test/%s.png" % name for name in ("a", "b", "c"))
        with patch.object(router.socket, "getaddrinfo", side_effect=socket.gaierror) as dns:
            for url in (a, b, a, c):
                self.assertIsNone(router.fetch_image(url))
            self.assertEqual(list(self.neg_cache), [a, c])
            self.assertEqual(dns.call_count, 3)
            self.assertIsNone(router.fetch_image(b))
            self.assertEqual(list(self.neg_cache), [c, b])
            self.assertEqual(dns.call_count, 4)

    def test_local_saturation_and_expired_deadline_do_not_cache_failures(self):
        url = "http://images.test/image.png"
        with patch.object(router.socket, "getaddrinfo", return_value=[dns_answer("192.0.2.8")]) as dns, \
                patch.object(router.socket, "socket", return_value=self.transport()) as sockets:
            self.assertIsNone(router.fetch_image(url, deadline=time.monotonic() - 1))
            with self.slots, self.slots:
                self.assertIsNone(router.fetch_image(url))
            self.assertFalse(self.neg_cache)
            dns.assert_not_called()
            sockets.assert_not_called()
            self.assertEqual(router.fetch_image(url), DATA_URL)

    def test_inline_images_counts_each_unresolved_remote_url_including_expired_budget(self):
        ok, bad, late = ("https://images.test/%s.png" % name for name in ("ok", "bad", "late"))
        messages = [{"content": [image_part(ok), image_part(bad), image_part(DATA_URL)]},
                    {"content": "text"},
                    {"content": [image_part(late)]}]
        now = [100.0]

        def fetch(url, deadline):
            self.assertEqual(deadline, 103.0)
            now[0] += 2
            return DATA_URL if url == ok else None

        with patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(router, "fetch_image", side_effect=fetch) as fetch_mock:
            self.assertEqual(router.inline_images(messages), 2)
        self.assertEqual([call.args[0] for call in fetch_mock.call_args_list], [ok, bad])
        self.assertEqual(messages, [{"content": [image_part(DATA_URL), image_part(bad), image_part(DATA_URL)]},
                                    {"content": "text"}, {"content": [image_part(late)]}])

    def test_chat_post_preserves_gateway_400_and_logs_remote_image_failure(self):
        url = "http://unreachable.test/image.png"
        message = "use an inline Base64 PNG/JPEG image or MP4 video; remote URLs are disabled"
        error = json.dumps({"error": {"message": message}}).encode()
        received = []
        request_finished = threading.Event()

        class Gateway(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, body["messages"][0]["content"][0]["image_url"]["url"]))
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(error)))
                self.end_headers()
                self.wfile.write(error)

            def log_message(self, fmt, *args):
                pass

        class Handler(router.Handler):
            def do_POST(self):
                try:
                    super().do_POST()
                finally:
                    request_finished.set()

        address_lookup = socket.getaddrinfo

        def resolve(host, *args, **kwargs):
            if host == "unreachable.test":
                raise socket.gaierror("unavailable")
            return address_lookup(host, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
                running(ThreadingHTTPServer(("127.0.0.1", 0), Gateway)) as gateway:
            capture_dir = Path(directory, "captures")
            config = Path(directory, "router.json")
            base = f"http://127.0.0.1:{gateway.server_port}/v1"
            config.write_text(json.dumps({"fusion": {"openai_base": base, "anthropic_base": base,
                                                     "model": "fusion-test", "timeout_seconds": 3},
                                          "models": {}, "capture_dir": str(capture_dir)}))
            Handler.config = router.Config(str(config))
            server = router.Server(("127.0.0.1", 0), Handler)
            body = json.dumps({"model": "fusion-test",
                               "messages": [{"role": "user", "content": [image_part(url)]}]})
            with running(server), patch.object(router.socket, "getaddrinfo", side_effect=resolve):
                connection = http.client.HTTPConnection(*server.server_address, timeout=3)
                try:
                    connection.request("POST", "/v1/chat/completions", body,
                                       {"Content-Type": "application/json"})
                    with connection.getresponse() as response:
                        self.assertEqual(response.status, 400)
                        self.assertEqual(json.load(response), {"error": {
                            "type": "invalid_request_error", "message": message,
                        }})
                    self.assertTrue(request_finished.wait(3))
                finally:
                    connection.close()
            self.assertTrue(router.flush_captures())
            (metadata,) = capture_dir.glob("*/*.meta.json")
            capture_info = json.loads(metadata.read_text())
        self.assertEqual(received, [("/v1/chat/completions", url)])
        (request_log,) = [call.kwargs for call in self.log.call_args_list
                          if call.kwargs.get("route") == "fusion"]
        for record in (request_log, capture_info):
            self.assertEqual(record["status"], 400)
            self.assertEqual(record["note"], "remote_image_fetch_failed")
            self.assertEqual(record["adjusted"]["remote_images_failed"], 1)


class DashboardAnalystTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.deployment = Path(tmp.name) / "deployment with spaces"
        patcher = patch.object(dashboard_agg, "D", str(self.deployment))
        patcher.start()
        self.addCleanup(patcher.stop)

    def local_log(self, day):
        return self.deployment / "captures" / "gateway" / day / "analysts.jsonl"

    def test_load_analysts_merges_days(self):
        start = "2026-12-10T23:59:00Z"
        end = "2026-12-11T00:01:00Z"

        def analyst(stamp, port, prompt, cached, elapsed, *, status=200, completion=25,
                    length=False, **tags):
            return dict(t=stamp, url=f"http://127.0.0.1:{port}/v1/chat/completions",
                        status=status, elapsed_seconds=elapsed, response={
                            "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                      "prompt_tokens_details": {"cached_tokens": cached}},
                            "choices": [{"finish_reason": "length" if length else "stop"}],
                        }, **tags)

        def write_rows(path, *rows):
            path.parent.mkdir(parents=True)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

        day = start[:10]
        write_rows(
            self.local_log(day),
            analyst(start, 19401, 1200, 300, 2),
            analyst(start, 19401, 200, 90, 20, completion=20),
            analyst(start, 19392, 205, 50, 1),
            analyst(start, 19393, 300, 53, 3),
            analyst(start, 19394, 201, 13, 4),
            analyst("2026-12-10T23:58:59Z", 19394, 999, 999, 99),
        )
        day = end[:10]
        write_rows(
            self.local_log(day),
            analyst(end, 19499, 280, 30, 6, status=502, cell="d12_memo", length=True),
            analyst(end, 19391, 100, 10, 1, completion=10),
            analyst(end, 19392, 405, 120, 5, length=True),
            analyst(end, 19393, 400, 104, 8, status=429),
            analyst(end, 19393, 500, 220, 12),
            analyst(end, 19394, 301, 30, None),
            analyst("2026-12-11T00:01:01Z", 19394, 999, 999, 99),
        )
        with patch.object(dashboard_agg.subprocess, "run") as run:
            groups, notes, names = dashboard_agg.load_analysts(
                dashboard_agg.parse_t(start), dashboard_agg.parse_t(end), {"peers": []},
            )
        run.assert_not_called()
        self.assertEqual(notes, [])
        self.assertEqual(names, ["D16", "D9", "D13"])
        self.assertEqual(groups["probe_count"], 2)
        expected = {
            "d12_memo": (2, 1, 1, 2, 1480, 330, 2, 6, 6, 6),
            "D16": (2, 2, 1, 0, 610, 170, 2, 5, 5, 5),
            "D9": (3, 2, 0, 0, 1200, 377, 3, 8, 12, 12),
            "D13": (2, 2, 0, 0, 502, 43, 1, 4, 4, 4),
        }
        for name, metrics in expected.items():
            with self.subTest(group=name):
                count, ok, truncated, probes, prompt, cached, n, p50, p90, maximum = metrics
                self.assertEqual(groups[name], {
                    "count": count, "ok_count": ok, "length_trunc_count": truncated,
                    "probe_count": probes, "prompt_tokens": prompt, "cached_tokens": cached,
                    "elapsed": {"n": n, "p50": p50, "p90": p90, "max": maximum},
                    "cache_hit_rate": round(cached / prompt, 4),
                })

    def test_load_analysts_reports_no_files(self):
        stamp = dashboard_agg.parse_t("2026-12-10T00:00:00Z")
        with patch.object(dashboard_agg.subprocess, "run") as run:
            _, notes, _ = dashboard_agg.load_analysts(stamp, stamp, {"peers": []})
        run.assert_not_called()
        self.assertEqual(notes, ["窗口涉及的日期没有会诊日志"])


if __name__ == "__main__":
    unittest.main()
