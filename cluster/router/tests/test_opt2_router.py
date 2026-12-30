from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from test_kv_pressure_upgrade import RouterConfigTestCase
from test_router_audit_fixes import dns_answer, image_address, make_handler, read_wire_response


START = b'event: message_start\ndata: {"type":"message_start","message":{}}\n\n'
PING = b'event: ping\ndata: {"type":"ping"}\n\n'
STOP = b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
DELTA = (b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
         b'"delta":{"type":"text_delta","text":"hello"}}\n\n')


class AnthropicStreamTests(unittest.TestCase):
    def relay(self, payload, *, caller_gone=False):
        handler = make_handler()
        handler.path = "/v1/messages"
        handler._caller_gone = Mock(return_value=caller_gone)
        response = BytesIO(payload)
        response.status = 200
        response.getheader = {"Content-Type": "text/event-stream"}.get
        upstream = router.ActiveUpstream()
        result = handler._relay_fusion_response(
            response, "model", "fusion", True, None, upstream
        )
        return handler, upstream, result

    def test_capture_counts_first_non_ping_data(self):
        handler = make_handler()
        handler.command, handler.path = "POST", "/v1/messages"
        with patch.object(router.time, "monotonic", side_effect=range(8)):
            capture = router.Capture(".", handler, b"{}", bodies=False)
            capture.write(b"HTTP/1.1 200 OK\r\n\r\n")
            for ping in (b"event: ping\n\n", PING, b'data: {"type": "ping"}\n\n',
                         b'data: {"type":"ping"}\n\n'):
                capture.write(ping)
                self.assertIsNone(capture.first_data_seconds)
            capture.write(START)
            self.assertEqual(capture.first_data_seconds, 6.0)
            capture.write(DELTA)
            self.assertEqual(capture.first_data_seconds, 6.0)

    @patch.object(router, "SSE_HOLD_SECONDS", 0)
    def test_ping_only_stream_remains_uncommitted_even_at_hold_deadline(self):
        for ping in (PING, b'event: ping\n: heartbeat\n\n',
                     b'data: {"type": "ping"}\n\n', b'data: {"type":"ping"}\n\n',
                     b'event: ping\ndata: {}\ndata: {}\n\n'):
            with self.subTest(ping=ping):
                handler, upstream, result = self.relay(ping)
                status, data = read_wire_response(handler)
                self.assertEqual(result, (502, "empty_stream:no_terminator"))
                self.assertEqual(status, 502)
                self.assertTrue(upstream.delivered)
                self.assertIn("ended early", json.loads(data)["error"]["message"])

    def test_precommit_stop_reports_502_after_ping_or_as_first_event(self):
        for prefix in (b"", PING):
            with self.subTest(prefix=prefix):
                handler, upstream, result = self.relay(prefix + STOP)
                status, data = read_wire_response(handler)
                self.assertEqual((result, status), ((502, "empty_stream:no_output"), 502))
                self.assertTrue(upstream.delivered)
                self.assertEqual(json.loads(data), {
                    "type": "error",
                    "error": {"type": "api_error", "message": "upstream produced no output"},
                })

    def test_precommit_stop_does_not_write_to_a_disconnected_caller(self):
        handler, upstream, result = self.relay(STOP, caller_gone=True)
        self.assertEqual(result, (499, "caller_gone"))
        self.assertFalse(upstream.delivered)
        self.assertEqual(handler.wfile.getvalue(), b"")

    def test_ping_after_message_start_is_relayed(self):
        handler, upstream, result = self.relay(START + PING + DELTA + STOP)
        status, data = read_wire_response(handler)
        self.assertEqual((result, status), ((200, None), 200))
        self.assertTrue(upstream.delivered)
        self.assertIn(b'event: ping\ndata: {"type": "ping"}\n\n', data)


class ThinkingTests(RouterConfigTestCase):
    def test_parses_json_object_without_mutating_body(self):
        for value, asked, effort in (('{"enable_thinking": true}', True, None),
                                     ('{"enable_thinking": false}', False, "high"),
                                     ('{"reasoning_effort":"high"}', True, None),
                                     ("[]", False, None), ("null", False, None),
                                     ("{malformed", False, None)):
            with self.subTest(value=value):
                body = {"chat_template_kwargs": value}
                self.assertIs(router.caller_asked_thinking(body, effort), asked)
                self.assertEqual(body, {"chat_template_kwargs": value})

    def test_default_off_policy_preserves_explicit_string_setting_through_post(self):
        config = self.make_config([])
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                body = json.dumps({
                    "model": "example-fusion-general", "messages": [{"role": "user", "content": "x"}],
                    "chat_template_kwargs": json.dumps({"enable_thinking": enabled}),
                }).encode()
                request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: router.test\r\n"
                           b"Content-Length: %d\r\n\r\n" % len(body)) + body
                handler = make_handler(config, request)
                handler.relay_fusion = Mock(return_value=(200, None))
                with patch.object(router, "read_thinking_policy", return_value="default-off"), \
                        patch.object(router, "log"):
                    handler.handle_one_request()
                translated = handler.relay_fusion.call_args[0][1]
                self.assertIs(translated["chat_template_kwargs"]["enable_thinking"], enabled)


class AffinityDefaultsTests(unittest.TestCase):
    def test_spill_and_headroom_default_and_environment_override(self):
        settings = {"ROUTER_HEAVY_LANE_SPILL_LEAD": "7.0",
                    "ROUTER_AFFINITY_SATURATION_HEADROOM": "2.0"}
        env = {key: value for key, value in os.environ.items() if key not in settings}
        command = [sys.executable, "-c", "import backup_router as r;"
                   "print(r.HEAVY_LANE_SPILL_LEAD, r.AFFINITY_SATURATION_HEADROOM)"]
        directory = Path(__file__).resolve().parents[1]
        self.assertEqual(subprocess.check_output(command, cwd=directory, env=env, timeout=5), b"5.0 1.0\n")
        self.assertEqual(subprocess.check_output(command, cwd=directory, env={**env, **settings}, timeout=5),
                         b"7.0 2.0\n")


@patch.multiple(router, AFFINITY_QUEUE_LEAD_HEAVY=10.0, HEAVY_LANE_SPILL_LEAD=5.0,
                AFFINITY_SATURATION_HEADROOM=4.0, AFFINITY_HEAVY_BYTES=128 * 1024)
class AffinityTests(RouterConfigTestCase):
    def setUp(self):
        self.config = self.make_config([{"name": "peer-%d" % n} for n in range(9)])
        self.peers = self.config.fusion_peers
        for peer in self.peers:
            peer._health = {"active": 0, "queued": 0, "max_active": 16}
            peer._remote_load = Mock(return_value=0.0)
        self.config.heavy_lane_peers = frozenset(peer.name for peer in self.peers[:2])

    def test_active_capacity_requires_a_positive_value(self):
        peer = self.peers[0]
        for health, expected in (({"max_active": "16"}, 16), ({"max_active": 0}, None),
                                 ({"max_active": -1}, None), ({}, None), (None, None)):
            with self.subTest(health=health):
                peer._health = health
                self.assertEqual(peer.active_capacity(), expected)

    def test_saturation_escape_uses_raw_depth_and_preserves_busy_affinity(self):
        pool = self.peers[:2]
        sticky = pool[0].name
        for depths, scores, expected in (
            ((16, 6), (16, 11), 1),
            ((16, 12), (16, 17), 1),
            ((17, 12), (17, 17), 1),
            ((16, 13), (16, 13), 0),
            ((13, 5), (13, 5), 0),
        ):
            with self.subTest(depths=depths, scores=scores):
                order = self.config._order_by_load(
                    pool, scores, None, sticky=sticky, raw_depths=depths, sticky_lead=10
                )
                self.assertEqual(order, [expected, 1 - expected])

    def test_forty_concurrent_identical_giant_prompts_do_not_queue_on_a_single_peer(self):
        body = {"messages": [{"role": "user", "content": "x" * (420 * 1024)}]}
        raw = json.dumps(body).encode()
        key = router.affinity_key(raw, body)
        self.assertTrue(router.is_giant_request(body, len(raw)))
        weight = router.request_extra_weight(len(raw))
        start = Barrier(40, timeout=5)

        def reserve(_):
            start.wait()
            peers, _ = self.config.peer_order(
                key, request_bytes=len(raw), is_giant=True, reserve_weight=weight
            )
            return peers[0].name

        # Keep all reservations open until every concurrent caller is dispatched.
        with ThreadPoolExecutor(max_workers=40) as workers:
            distribution = Counter(workers.map(reserve, range(40)))
        self.assertEqual(sum(distribution.values()), 40)
        self.assertGreaterEqual(len(distribution), 4, distribution)
        self.assertLessEqual(max(distribution.values()), 16, distribution)


@patch.object(router, "ipaddress", SimpleNamespace(ip_address=image_address))
class ImageTests(unittest.TestCase):
    png = b"\x89PNG\r\n\x1a\n"
    data_url = "data:image/png;base64,iVBORw0KGgo="

    def setUp(self):
        self.cache = OrderedDict()
        cache = patch.multiple(router, IMAGE_CACHE=self.cache, IMAGE_NEG_CACHE=OrderedDict(),
                               IMAGE_CACHE_MAX_ENTRIES=10,
                               IMAGE_CACHE_MAX_BYTES=10_000, IMAGE_CACHE_TTL_SECONDS=30,
                               log=Mock())
        cache.start()
        self.addCleanup(cache.stop)

    def transport(self, status=b"200 OK", body=None, location=None):
        body = self.png if body is None else body
        response = (b"HTTP/1.1 " + status + b"\r\n"
                    b"Content-Length: %d\r\n" % len(body))
        if location:
            response += b"Location: " + location.encode("ascii") + b"\r\n"
        conn = Mock()
        conn.makefile.return_value = BytesIO(response + b"\r\n" + body)
        return conn

    def test_https_connects_to_resolved_ip_with_original_tls_name_and_host(self):
        if not getattr(router.http.client, "ssl", None):
            self.skipTest("Python was built without TLS")
        hostname = "images.test"
        port = 8443
        ip = "192.0.2.8"
        address = (ip, port)
        tcp, tls = Mock(), self.transport()
        tls_context = Mock()
        tls_context.wrap_socket.return_value = tls
        with patch.object(router.socket, "getaddrinfo", return_value=[
            (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", address),
        ]) as resolve, patch.object(router.socket, "socket", return_value=tcp), \
                patch.object(router.http.client.ssl, "_create_default_https_context",
                             return_value=tls_context), \
                patch.dict("os.environ", {"HTTPS_PROXY": "http://proxy.test:8080"}):
            result = router.fetch_image("https://%s:%d/image.png?variant=a" % (hostname, port))
        self.assertEqual(result, self.data_url)
        self.assertEqual(resolve.call_count, 1)
        self.assertEqual(resolve.call_args[0][:2], (hostname, port))
        tcp.connect.assert_called_once_with(address)
        self.assertEqual(tls_context.wrap_socket.call_args.args, (tcp,))
        self.assertEqual(tls_context.wrap_socket.call_args.kwargs["server_hostname"], hostname)
        request = tls.sendall.call_args[0][0]
        self.assertIn(b"GET /image.png?variant=a HTTP/1.1\r\n", request)
        self.assertIn(b"Host: images.test:8443\r\n", request)
        tls.close.assert_called()

    def test_redirects_revalidate_destinations_and_close_each_connection(self):
        urls = ["http://image%d.test/image.png" % n for n in range(3)]
        first = self.transport(b"302 Found", b"", urls[1])
        second = self.transport(b"307 Temporary Redirect", b"", urls[2])

        def resolve(host, port, **kwargs):
            addresses = {"image0.test": "192.0.2.8", "image1.test": "192.0.2.9",
                         "image2.test": "127.0.0.1"}
            return [dns_answer(addresses[host])]

        with patch.dict(os.environ, {"HTTP_PROXY": "http://proxy.test:8080"}), \
                patch.object(router.socket, "getaddrinfo", side_effect=resolve) as lookup, \
                patch.object(router.socket, "socket", side_effect=[first, second]) as sockets:
            self.assertIsNone(router.fetch_image(urls[0]))
        self.assertEqual([call.args[0] for call in lookup.call_args_list],
                         ["image0.test", "image1.test", "image2.test"])
        self.assertEqual(sockets.call_count, 2)
        first.close.assert_called()
        second.close.assert_called()
        self.assertFalse(self.cache)

    def test_follows_three_redirects_and_rejects_a_fourth(self):
        start = "http://images.test/0.png"
        for redirects in (3, 4):
            with self.subTest(redirects=redirects):
                self.cache.clear()
                replies = [self.transport(b"302 Found", b"", "/%d.png" % (n + 1))
                           for n in range(redirects)]
                replies.append(self.transport())
                with patch.object(router.socket, "getaddrinfo",
                                  return_value=[dns_answer("192.0.2.8")]), \
                        patch.object(router.socket, "socket", side_effect=replies) as sockets:
                    self.assertEqual(router.fetch_image(start),
                                     self.data_url if redirects == 3 else None)
                self.assertEqual(sockets.call_count, 4)

    def test_cache_byte_and_entry_limits_evict_least_recently_used(self):
        urls = ["http://images.test/%d.png" % n for n in range(3)]
        two_entries = 2 * (len(urls[0]) + len(self.data_url))
        for limits in ({"IMAGE_CACHE_MAX_BYTES": two_entries},
                       {"IMAGE_CACHE_MAX_ENTRIES": 2}):
            with self.subTest(limits=limits):
                self.cache.clear()
                with patch.multiple(router, **limits), \
                        patch.object(router.socket, "getaddrinfo",
                                     return_value=[dns_answer("192.0.2.8")]), \
                        patch.object(router.socket, "socket",
                                     side_effect=lambda *args: self.transport()) as sockets:
                    for url in (urls[0], urls[1], urls[0], urls[2]):
                        self.assertEqual(router.fetch_image(url), self.data_url)
                self.assertEqual(sockets.call_count, 3)
                self.assertEqual(list(self.cache), [urls[0], urls[2]])

    def test_cache_expiry_refetches_and_does_not_store_oversize_entry(self):
        url = "http://images.test/image.png"
        now = [100.0]
        with patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(router.socket, "getaddrinfo",
                             return_value=[dns_answer("192.0.2.8")]), \
                patch.object(router.socket, "socket",
                             side_effect=lambda *args: self.transport()) as sockets:
            self.assertEqual(router.fetch_image(url), self.data_url)
            now[0] += 29
            self.assertEqual(router.fetch_image(url), self.data_url)
            self.assertEqual(sockets.call_count, 1)
            now[0] += 2
            self.assertEqual(router.fetch_image(url), self.data_url)
            self.assertEqual(sockets.call_count, 2)
            self.cache.clear()
            with patch.object(router, "IMAGE_CACHE_MAX_BYTES", 1):
                self.assertEqual(router.fetch_image(url), self.data_url)
                self.assertNotIn(url, self.cache)

    def test_inline_images_uses_one_deadline_across_messages(self):
        urls = ["http://images.test/%d.png" % n for n in range(4)]
        messages = [{"content": [{"type": "image_url", "image_url": {"url": url}}]} for url in urls]
        now = [100.0]

        def fetch(url, deadline):
            self.assertEqual(deadline, 103)
            now[0] += 1.6
            return self.data_url if url == urls[0] else None

        with patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(router, "IMAGE_FETCH_REQUEST_BUDGET_SECONDS", 3), \
                patch.object(router, "fetch_image", side_effect=fetch) as fetch_mock:
            router.inline_images(messages)
        self.assertEqual([call.args[0] for call in fetch_mock.call_args_list], urls[:2])
        actual = [message["content"][0]["image_url"]["url"] for message in messages]
        self.assertEqual(actual, [self.data_url] + urls[1:])

    def test_inline_images_budget_returns_while_slow_dns_is_pending(self):
        started, release, finished = Event(), Event(), Event()
        url = "http://images.test/image.png"
        image_url = {"url": url}
        messages = [{"content": [{"type": "image_url", "image_url": image_url}]}]

        def resolve(*args, **kwargs):
            started.set()
            try:
                release.wait(3)
                raise socket.gaierror("resolution canceled")
            finally:
                finished.set()

        with patch.object(router, "IMAGE_FETCH_REQUEST_BUDGET_SECONDS", 0.2), \
                patch.object(router.socket, "getaddrinfo", side_effect=resolve) as lookup:
            try:
                with ThreadPoolExecutor(max_workers=1) as caller:
                    request = caller.submit(router.inline_images, messages)
                    self.assertTrue(started.wait(1))
                    request.result(timeout=1)
                    self.assertFalse(finished.is_set())
                    self.assertEqual(image_url["url"], url)
                self.assertEqual(lookup.call_count, 1)
            finally:
                release.set()
                if started.is_set():
                    self.assertTrue(finished.wait(1))

    def test_expired_fetch_interrupts_socket_waiting_for_http_headers(self):
        started, shutdown, closed = Event(), Event(), Event()
        tcp = Mock()
        tcp.shutdown.side_effect = lambda _: shutdown.set()
        tcp.close.side_effect = closed.set

        def read_response(*args, **kwargs):
            started.set()
            shutdown.wait(2)
            raise OSError("test transport stopped")

        tcp.makefile.side_effect = read_response
        with patch.object(router.socket, "getaddrinfo", return_value=[dns_answer("192.0.2.8")]), \
                patch.object(router.socket, "socket", return_value=tcp), \
                patch.object(router, "IMAGE_FETCH_REQUEST_BUDGET_SECONDS", 0.2):
            try:
                self.assertIsNone(router.fetch_image("http://images.test/image.png"))
                self.assertTrue(started.is_set())
                tcp.shutdown.assert_called_once_with(socket.SHUT_RDWR)
            finally:
                shutdown.set()
                if started.is_set():
                    self.assertTrue(closed.wait(1))


class HealthProbeTests(unittest.TestCase):
    request = b"GET /health HTTP/1.1\r\nHost: router.test\r\n\r\n"

    def make_config(self, peers):
        return SimpleNamespace(
            fusion_peers=peers, fusion_openai="http://gateway.test/v1",
            fusion_anthropic="http://bridge.test/v1", fusion_model="example",
            thinking_policy_file=None, models={},
        )

    def request_health(self, config):
        handler = make_handler(config, self.request)
        handler.handle_one_request()
        status, body = read_wire_response(handler)
        return status, json.loads(body)

    def test_concurrent_health_requests_share_probe_batch_and_cache_expiry(self):
        config = self.make_config([])
        started, release = Event(), Event()
        requests = Barrier(8, timeout=3)
        now = [100.0]

        def probe(_handler, base, *, anthropic=False):
            started.set()
            if not release.wait(3):
                raise RuntimeError("test did not release probe")
            return "down" if anthropic else "ok"

        def request(_):
            requests.wait()
            return self.request_health(config)

        with patch.object(router.Handler, "probe", autospec=True, side_effect=probe) as mock_probe, \
                patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(router, "HEALTH_PROBE_TTL_SECONDS", 1.5), \
                ThreadPoolExecutor(max_workers=8) as callers:
            results = [callers.submit(request, n) for n in range(8)]
            try:
                self.assertTrue(started.wait(1))
                self.assertLessEqual(mock_probe.call_count, 2)
                self.assertTrue(all(not future.done() for future in results))
            finally:
                release.set()
            for future in results:
                status, body = future.result(timeout=3)
                self.assertEqual((status, body["openai"], body["anthropic"]), (503, "ok", "down"))
            self.assertEqual(mock_probe.call_count, 2)
            now[0] += 1.4
            self.assertEqual(self.request_health(config)[0], 503)
            self.assertEqual(mock_probe.call_count, 2)
            now[0] += 0.2
            self.assertEqual(self.request_health(config)[0], 503)
            self.assertEqual(mock_probe.call_count, 4)

    def test_live_health_result_does_not_start_batch_with_outstanding_slow_probe(self):
        peers = [
            router.Peer("slow", "http://slow.test/v1", "http://bridge.test/v1"),
            router.Peer("fast", "http://fast.test/v1", "http://bridge.test/v1"),
        ]
        config = self.make_config(peers)
        started, release = Event(), Event()
        now = [100.0]

        def probe(_handler, base, *, anthropic=False):
            if base != peers[0].openai:
                if not started.wait(2):
                    raise RuntimeError("slow probe was never scheduled")
                return "ok"
            started.set()
            release.wait(3)
            return "down"

        with patch.object(router.Handler, "probe", autospec=True, side_effect=probe) as mock_probe, \
                patch.object(router.time, "monotonic", side_effect=lambda: now[0]), \
                ThreadPoolExecutor(max_workers=3) as pool, \
                patch.object(router, "_health_probe_pool", pool):
            try:
                self.assertEqual(self.request_health(config)[0], 200)
                self.assertTrue(started.is_set())
                self.assertEqual(mock_probe.call_count, 3)
                now[0] += 2
                self.assertEqual(self.request_health(config)[0], 200)
                self.assertEqual(mock_probe.call_count, 3)
            finally:
                release.set()


class RequestFramingTests(unittest.TestCase):
    def read_body(self, headers, payload):
        handler = make_handler(request=payload)
        handler.headers = headers
        return handler.read_body()

    def test_invalid_content_length(self):
        for length in ("-1", "+1", "1_0", "1.0", "invalid", ""):
            with self.subTest(length=length), self.assertRaisesRegex(
                    ValueError, "invalid Content-Length"):
                self.read_body({"Content-Length": length}, b"")
        self.assertEqual(self.read_body({"Content-Length": "0"}, b""), b"")

    def test_rejects_short_content_length_and_chunk_reads(self):
        for headers, payload in (({"Content-Length": "5"}, b"abc"),
                                 ({"Transfer-Encoding": "chunked"}, b"5\r\nabc")):
            with self.subTest(headers=headers), self.assertRaisesRegex(
                    ValueError, "^incomplete request body$"):
                self.read_body(headers, payload)

    def test_rejects_malformed_chunk_size_and_missing_payload_crlf(self):
        headers = {"Transfer-Encoding": "chunked"}
        for payload in (b"5", b"+1\r\n", b"0x1\r\n", b"1\r\nx!!", b"1\r\nx\r"):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                self.read_body(headers, payload)
        self.assertEqual(self.read_body(headers, b"2;attr=value\r\nok\r\n0\r\n\r\n"), b"ok")

    def test_chunk_trailers_are_bounded_and_terminated(self):
        headers = {"Transfer-Encoding": "chunked"}
        prefix = b"1\r\nx\r\n0\r\n"
        trailers = b"X-Trailer: value\r\n" * 64
        self.assertEqual(self.read_body(headers, prefix + trailers + b"\r\n"), b"x")
        for payload in (prefix + trailers, prefix + trailers + b"X-Trailer: extra\r\n\r\n"):
            with self.assertRaises(ValueError):
                self.read_body(headers, payload)

    def test_truncated_body_returns_one_400_and_closes_connection(self):
        request = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: router.test\r\n"
                   b"Content-Length: 7\r\n\r\nabc")
        handler = make_handler(request=request)
        with patch.object(router, "log"):
            handler.handle_one_request()
        status, body = read_wire_response(handler)
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(body)["error"]["message"], "incomplete request body")
        self.assertTrue(handler.close_connection)


class ConnectionCleanupTests(unittest.TestCase):
    def test_connect_closes_when_socket_setup_fails(self):
        conn = Mock()
        conn.sock.settimeout.side_effect = OSError("test socket setup failed")
        with patch.object(router.http.client, "HTTPConnection", return_value=conn):
            with self.assertRaisesRegex(OSError, "socket setup failed"):
                router.connect("http://primary.test", "/messages", 2)
        conn.close.assert_called_once()

    def test_primary_closes_when_upstream_request_or_response_raises(self):
        for method in ("request", "getresponse"):
            with self.subTest(method=method):
                handler = make_handler(SimpleNamespace(primary_timeout=2))
                conn = Mock()
                getattr(conn, method).side_effect = OSError("upstream unavailable")
                with patch.object(router, "connect", return_value=(conn, "/chat/completions")):
                    reason = handler.try_primary({}, "http://primary.test", "/chat/completions",
                                                 b"{}", False)
                self.assertEqual(reason, "primary_OSError")
                conn.close.assert_called_once()
                self.assertEqual(handler.wfile.getvalue(), b"")

    def test_primary_closes_on_fallback_and_outer_error(self):
        for status in (503, 200):
            with self.subTest(status=status):
                handler = make_handler(SimpleNamespace(primary_timeout=2))
                conn = Mock()
                response = conn.getresponse.return_value
                response.status = status
                response.getheaders.side_effect = RuntimeError("relay failed")
                with patch.object(router, "connect", return_value=(conn, "/messages")):
                    if status == 200:
                        with self.assertRaisesRegex(RuntimeError, "relay failed"):
                            handler.try_primary({}, "http://primary.test", "/messages", b"{}", True)
                    else:
                        reason = handler.try_primary({}, "http://primary.test", "/messages",
                                                     b"{}", True)
                        self.assertEqual(reason, "primary_http_503")
                        response.read.assert_not_called()
                response.close.assert_called_once()
                conn.close.assert_called_once()

    def test_outer_handlers_close_after_headers_and_do_not_append_error(self):
        for method in ("POST", "GET"):
            with self.subTest(method=method):
                path = "/v1/chat/completions" if method == "POST" else "/v1/models"
                request = ("%s %s HTTP/1.1\r\nHost: router.test\r\n\r\n" % (method, path)).encode()
                handler = make_handler(SimpleNamespace(api_keys=[]), request)
                handler.protocol_version = "HTTP/1.1"

                def partial_response(*args):
                    handler.send_response(200)
                    handler.end_headers()
                    handler.wfile.write(b"partial body")
                    raise RuntimeError("response failed")

                handler.route = handler.model_rows = partial_response
                with patch.object(handler, "error", wraps=handler.error) as error, \
                        patch.object(router, "log"):
                    handler.handle_one_request()
                error.assert_not_called()
                self.assertTrue(handler._headers_sent)
                self.assertTrue(handler.close_connection)
                self.assertEqual(read_wire_response(handler), (200, b"partial body"))

    def test_next_request_can_send_error_before_headers(self):
        request = b"POST /v1/chat/completions HTTP/1.1\r\nHost: router.test\r\n\r\n"
        handler = make_handler(request=request + request)
        handler.protocol_version = "HTTP/1.1"

        def normal_response(*args):
            handler.send_json(200, {})

        handler.route = normal_response
        handler.handle_one_request()
        self.assertTrue(handler._headers_sent)
        handler.wfile = BytesIO()
        handler.route = Mock(side_effect=RuntimeError("request failed before response"))
        with patch.object(router, "log"):
            handler.handle_one_request()
        status, body = read_wire_response(handler)
        self.assertEqual(status, 400)
        self.assertIn("RuntimeError", json.loads(body)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
