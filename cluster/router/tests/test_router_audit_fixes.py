from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from cluster.router import backup_router as router


HERE = Path(__file__).resolve().parents[1]
DEFAULT_GATEWAY = "http://default-gateway.test/v1"
DEFAULT_BRIDGE = "http://default-bridge.test/v1"


def make_handler(config=None, request=b""):
    handler = object.__new__(router.Handler)
    handler.config = config
    handler.connection = None
    handler.client_address = ("127.0.0.1", 0)
    handler.request_version = "HTTP/1.1"
    handler.requestline = ""
    handler.headers = {}
    handler.capture, handler.capture_info = None, {}
    handler.rfile, handler.wfile = BytesIO(request), BytesIO()
    handler._poll_caller = Mock(return_value=False)
    handler.watch_caller = Mock()
    return handler


def read_wire_response(handler):
    head, body = handler.wfile.getvalue().split(b"\r\n\r\n", 1)
    return int(head.split(b" ", 2)[1]), body


class EnvironmentDefaultTests(unittest.TestCase):
    def test_giant_threshold_and_request_limit_defaults_and_overrides(self):
        command = [sys.executable, "-c", """
import json
import backup_router as r
print(json.dumps((r.GIANT_REQUEST_BYTES, r.MAX_REQUEST_BYTES,
                  r.is_giant_request({}, 400 * 1024 - 1),
                  r.is_giant_request({}, 400 * 1024))))
"""]
        env = os.environ.copy()
        env.pop("ROUTER_GIANT_REQUEST_BYTES", None)
        env.pop("ROUTER_MAX_REQUEST_BYTES", None)
        defaults = subprocess.check_output(command, cwd=HERE, env=env, timeout=5)
        self.assertEqual(json.loads(defaults), [409600, 200 * 1024 * 1024, False, True])
        env.update(ROUTER_GIANT_REQUEST_BYTES="409601", ROUTER_MAX_REQUEST_BYTES="1024")
        overrides = subprocess.check_output(command, cwd=HERE, env=env, timeout=5)
        self.assertEqual(json.loads(overrides), [409601, 1024, False, False])


class RelayFailoverTests(unittest.TestCase):
    def run_relay(self, peers, anthropic, results):
        handler = make_handler(Mock(fusion_peers=peers))

        def order(*args, reserve_weight, is_giant, **kwargs):
            peers[0].enter(reserve_weight, is_giant=is_giant)
            return peers, [0.0] * len(peers)

        handler.config.peer_order.side_effect = order
        handler._relay_fusion = Mock(side_effect=results)
        sub_path = "/messages" if anthropic else "/chat/completions"
        status, note = handler.relay_fusion(sub_path, {}, "model", "fusion", False, anthropic,
                                            request_bytes=512 * 1024, is_giant=True)
        self.assertEqual((status, note), (200, None))
        for peer in peers:
            self.assertEqual(peer._inflight, 0, peer.name)
            self.assertEqual(peer._inflight_extra_weight, 0, peer.name)
            self.assertEqual(peer.inflight_giants(), 0, peer.name)
        return handler

    def test_anthropic_fails_over_to_next_distinct_bridge(self):
        backup = "http://backup-bridge.test/v1"
        peers = [router.Peer(f"peer-{i}", f"http://openai-{i}.test/v1", DEFAULT_BRIDGE)
                 for i in range(11)]
        peers.insert(10, router.Peer("backup", "http://backup-gateway.test/v1", backup))
        handler = self.run_relay(peers, True, [(0, router.PEER_AWAY), (200, None)])
        attempts = handler._relay_fusion.call_args_list
        self.assertEqual([attempt[0][0] for attempt in attempts], [DEFAULT_BRIDGE, backup])
        self.assertEqual([attempt[1]["allow_handoff"] for attempt in attempts], [True, False])
        self.assertEqual(handler.capture_info["peers_away"], [f"peer-{i}" for i in range(10)])
        self.assertEqual(handler.capture_info["fusion_peer"], "backup")
        handler.config.remember_peer.assert_called_once_with(None, "backup")

    def test_only_shared_bridge_retains_final_attempt_behavior(self):
        peers = [router.Peer(name, DEFAULT_GATEWAY, DEFAULT_BRIDGE) for name in ("a", "b")]
        handler = self.run_relay(peers, True, [(200, None)])
        self.assertFalse(handler._relay_fusion.call_args[1]["allow_handoff"])

    def test_openai_keeps_attempting_distinct_gateway_bases(self):
        peers = [router.Peer(f"peer-{i}", f"http://openai-{i}.test/v1", DEFAULT_BRIDGE)
                 for i in range(3)]
        handler = self.run_relay(peers, False, [(0, router.PEER_AWAY)] * 2 + [(200, None)])
        attempts = handler._relay_fusion.call_args_list
        self.assertEqual([attempt[0][0] for attempt in attempts], [peer.openai for peer in peers])
        self.assertEqual([attempt[1]["allow_handoff"] for attempt in attempts], [True, True, False])


class HealthTests(unittest.TestCase):
    def request(self, peers, statuses, path="/health"):
        config = SimpleNamespace(fusion_peers=peers, fusion_openai=DEFAULT_GATEWAY,
                                 fusion_anthropic=DEFAULT_BRIDGE, fusion_model="fusion-model",
                                 thinking_policy_file=None,
                                 models={"model": ("model", {"family": "test", "primary": {}})})
        request = f"GET {path} HTTP/1.1\r\nHost: router.test\r\n\r\n".encode()
        handler = make_handler(config, request)

        def connect(base, target, timeout, connect_timeout=10):
            if (base, target) not in statuses:
                raise OSError("endpoint is unavailable")
            conn = Mock()
            conn.getresponse.return_value.status = statuses[base, target]
            return conn, target

        with patch.object(router, "connect", side_effect=connect) as connect_mock:
            with ThreadPoolExecutor(max_workers=4) as pool, \
                    patch.object(router, "_health_probe_pool", pool):
                handler.handle_one_request()
        status, body = read_wire_response(handler)
        attempts = [entry[0][:2] for entry in connect_mock.call_args_list]
        for args, kwargs in connect_mock.call_args_list:
            self.assertEqual(args[2], 3)
            self.assertEqual(kwargs.get("connect_timeout", args[3] if len(args) > 3 else None), 3)
        return status, json.loads(body), attempts

    @patch.object(router, "KV_METRICS_STALE_MAX_SECONDS", 15)
    def test_health_uses_live_peers(self):
        live_gateway = "http://live-gateway.test"
        live_bridge = "http://live-bridge.test"
        peers = [router.Peer("default", DEFAULT_GATEWAY, DEFAULT_BRIDGE),
                 router.Peer("duplicate", "http://second-gateway.test/v1", DEFAULT_BRIDGE),
                 router.Peer("healthy", live_gateway + "/v1", live_bridge + "/v1"),
                 router.Peer("drained", "http://drained-gateway.test/v1",
                             "http://drained-bridge.test/v1", drain_file="sentinel")]
        peers[-1].draining = Mock(return_value=True)
        peers[2].set_kv_usage(0.2)
        status, body, attempts = self.request(peers, {
            (DEFAULT_BRIDGE[:-3], "/health/liveliness"): 503,
            (live_gateway, "/health"): 200,
            (live_bridge, "/health/liveliness"): 200,
        })
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ok", "openai": "ok", "anthropic": "ok",
                                "thinking_policy": "passthrough", "fusion_model": "fusion-model",
                                "models": {"model": {"family": "test", "primary": False}},
                                "kv_poller_peers": 1})
        self.assertIn((live_gateway, "/health"), attempts)
        self.assertIn((live_bridge, "/health/liveliness"), attempts)
        self.assertFalse(any("drained" in base for base, _ in attempts))

    def test_health_falls_back_to_configured_bases_when_peer_list_is_empty(self):
        status, body, attempts = self.request([], {
            (DEFAULT_GATEWAY[:-3], "/health"): 200,
            (DEFAULT_BRIDGE[:-3], "/health/liveliness"): 200,
        })
        self.assertEqual((status, body["openai"], body["anthropic"]), (200, "ok", "ok"))
        self.assertIn((DEFAULT_GATEWAY[:-3], "/health"), attempts)
        self.assertIn((DEFAULT_BRIDGE[:-3], "/health/liveliness"), attempts)

    def test_health_reports_http_503_when_bridge_is_not_live(self):
        status, body, _ = self.request([], {
            (DEFAULT_GATEWAY[:-3], "/health"): 200,
            (DEFAULT_BRIDGE[:-3], "/health/liveliness"): 503,
            (DEFAULT_BRIDGE[:-3], "/health"): 200,
        }, path="/health?ready=1")
        self.assertEqual((status, body["status"], body["anthropic"]),
                         (503, "unreachable: anthropic", "down"))

    def test_health_probes_a_shared_unreachable_bridge_once(self):
        peers = [router.Peer(name, DEFAULT_GATEWAY, DEFAULT_BRIDGE) for name in ("a", "b", "c")]
        status, body, attempts = self.request(peers, {
            (DEFAULT_GATEWAY[:-3], "/health"): 200,
        })
        self.assertEqual((status, body["anthropic"]), (503, "down"))
        self.assertEqual(attempts.count((DEFAULT_BRIDGE[:-3], "/health/liveliness")), 1)

    def test_all_drained_peers_are_not_probed(self):
        peer = router.Peer("drained", DEFAULT_GATEWAY, DEFAULT_BRIDGE)
        peer.draining = Mock(return_value=True)
        status, body, attempts = self.request([peer], {})
        self.assertEqual((status, body["openai"], body["anthropic"], attempts),
                         (503, "down", "down", []))

    def test_other_get_routes_keep_only_400(self):
        status, body, attempts = self.request([], {}, path="/missing")
        self.assertEqual((status, attempts), (400, []))
        self.assertEqual(body["error"]["message"], "unknown path")


def image_address(address):
    # Treat only these documentation fixtures as global for simulated DNS.
    # All negative cases still exercise the standard address classifier.
    import ipaddress
    if address in ("192.0.2.8", "192.0.2.9", "2001:db8::1"):
        return SimpleNamespace(is_global=True, is_loopback=False, is_private=False,
                               is_link_local=False, is_multicast=False, is_reserved=False,
                               is_unspecified=False)
    if address == "::ffff:192.0.2.8":
        return SimpleNamespace(ipv4_mapped=image_address("192.0.2.8"))
    return ipaddress.ip_address(address)


def dns_answer(address):
    if ":" in address:
        return (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (address, 0, 0, 0))
    return (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 0))


@patch.object(router, "ipaddress", SimpleNamespace(ip_address=image_address))
class ImageFetchTests(unittest.TestCase):
    url = "http://images.test/image.png"
    png = b"\x89PNG\r\n\x1a\n"

    def setUp(self):
        for target, replacement in (("IMAGE_CACHE", OrderedDict()),
                                    ("IMAGE_NEG_CACHE", OrderedDict()), ("log", Mock())):
            mock = patch.object(router, target, replacement)
            mock.start()
            self.addCleanup(mock.stop)

    def test_url_validation_disallows_local_and_special_addresses(self):
        addresses = ("198.51.100.1", "127.0.0.1", "0.0.0.0", "::1", "fc00::1",
                     "fe80::1", "ff02::1", "::", "::ffff:127.0.0.1", "::ffff:198.51.100.1")
        with patch.object(router.socket, "getaddrinfo") as lookup:
            for address in addresses:
                with self.subTest(address=address):
                    lookup.return_value = [dns_answer("192.0.2.8"), dns_answer(address)]
                    self.assertFalse(router._is_public_url(self.url))
            lookup.return_value = [dns_answer(address) for address in
                                   ("192.0.2.8", "2001:db8::1", "::ffff:192.0.2.8")]
            self.assertTrue(router._is_public_url(self.url))
            lookup.side_effect = socket.gaierror("unresolvable")
            self.assertFalse(router._is_public_url(self.url))
            lookup.reset_mock()
            for url in ("file:///tmp/image.png", "ftp://images.test/p.png",
                        "http:///image.png", "http://[broken"):
                with self.subTest(url=url):
                    self.assertFalse(router._is_public_url(url))
            lookup.assert_not_called()

    def fetch_with_transport(self, redirects):
        opened = []

        def resolve(host, port, *args, **kwargs):
            return [dns_answer("127.0.0.1" if host == "127.0.0.1" else "192.0.2.8")]

        def http_connection(host, port, address, timeout):
            connection = Mock()

            def request(method, path):
                url = f"http://{host}{path}"
                opened.append(url)
                redirect = redirects.get(url)
                response = SimpleNamespace(status=302 if redirect else 200,
                                           getheader=lambda name: redirect,
                                           read1=BytesIO(b"" if redirect else self.png).read1)
                connection.getresponse.return_value = nullcontext(response)

            connection.request.side_effect = request
            return connection

        with patch.object(router.socket, "getaddrinfo", side_effect=resolve), \
                patch.object(router, "_PinnedImageHTTPConnection", side_effect=http_connection):
            result = router.fetch_image(self.url)
        return result, opened

    def test_fetch_blocks_private_initial_url_before_transport(self):
        self.url = "http://127.0.0.1/image.png"
        self.assertEqual(self.fetch_with_transport({}), (None, []))

    def test_fetch_revalidates_each_redirect_target(self):
        intermediate = "http://public-target.test/image.png"
        loopback = "http://127.0.0.1/image.png"
        self.assertEqual(self.fetch_with_transport({self.url: intermediate, intermediate: loopback}),
                         (None, [self.url, intermediate]))
        self.assertEqual(router.IMAGE_CACHE, {})

    def test_public_redirect_still_loads_and_caches_image(self):
        destination = "http://public-target.test/image.png"
        value, requests = self.fetch_with_transport({self.url: destination})
        self.assertEqual(value, "data:image/png;base64,iVBORw0KGgo=")
        self.assertEqual(requests, [self.url, destination])
        self.assertEqual(router.IMAGE_CACHE[self.url][1], value)
        self.assertEqual(self.fetch_with_transport({}), (value, []))

    def test_cache_lookup_insertion_and_eviction_hold_lock(self):
        class LockedCache(OrderedDict):
            def get(cache, key, default=None):
                self.assertTrue(router.IMAGE_CACHE_LOCK.locked())
                return super().get(key, default)

            def __setitem__(cache, key, value):
                self.assertTrue(router.IMAGE_CACHE_LOCK.locked())
                return super().__setitem__(key, value)

            def pop(cache, key, *args):
                self.assertTrue(router.IMAGE_CACHE_LOCK.locked())
                return super().pop(key, *args)

            def popitem(cache, last=True):
                self.assertTrue(router.IMAGE_CACHE_LOCK.locked())
                return super().popitem(last=last)

            def move_to_end(cache, key, last=True):
                self.assertTrue(router.IMAGE_CACHE_LOCK.locked())
                return super().move_to_end(key, last=last)

        with router.IMAGE_CACHE_LOCK:
            cache = LockedCache({"prior": (float("inf"), "data:image/png;base64,prior", 32)})
        with patch.multiple(router, IMAGE_CACHE=cache, IMAGE_CACHE_MAX_ENTRIES=1):
            result, _ = self.fetch_with_transport({})
            self.assertIsNotNone(result)
            self.assertEqual(list(cache), [self.url])
            self.assertEqual(cache[self.url][1], result)
            self.assertEqual(self.fetch_with_transport({}), (result, []))


@patch.object(router, "MAX_REQUEST_BYTES", 5)
class RequestBoundsTests(unittest.TestCase):
    def reader(self, headers, raw):
        handler = make_handler(request=raw)
        handler.headers = headers
        handler.rfile = Mock(wraps=handler.rfile)
        return handler

    def test_accepts_limit_for_content_length_and_chunked_bodies(self):
        for headers, raw in (({"Content-Length": "5"}, b"hello"),
                             ({"Transfer-Encoding": "chunked"},
                              b"2;part=yes\r\nhe\r\n3\r\nllo\r\n0\r\nExtra: value\r\n\r\n")):
            with self.subTest(headers=headers):
                self.assertEqual(self.reader(headers, raw).read_body(), b"hello")

    def test_invalid_content_length_is_rejected_before_reading(self):
        for length in ("-1", "6"):
            with self.subTest(length=length):
                handler = self.reader({"Content-Length": length}, b"body")
                with self.assertRaises(ValueError):
                    handler.read_body()
                handler.rfile.read.assert_not_called()

    def test_invalid_chunk_size_is_rejected_before_chunk_read(self):
        for raw, expected in ((b"-1\r\n", []), (b"6\r\n", []),
                              (b"3\r\nfoo\r\n3\r\nbar\r\n0\r\n\r\n", [call(3), call(2)])):
            with self.subTest(raw=raw):
                handler = self.reader({"Transfer-Encoding": "chunked"}, raw)
                with self.assertRaises(ValueError):
                    handler.read_body()
                self.assertEqual(handler.rfile.read.call_args_list, expected)

    def test_api_returns_clean_400_for_body_bounds(self):
        for path, raw in (("/v1/chat/completions", b"Content-Length: -1\r\n\r\n"),
                          ("/v1/messages", b"Transfer-Encoding: chunked\r\n\r\n6\r\n")):
            with self.subTest(path=path):
                request = f"POST {path} HTTP/1.1\r\nHost: router.test\r\n".encode() + raw
                handler = make_handler(Mock(capture_dir=None), request)
                handler.handle_one_request()
                status, data = read_wire_response(handler)
                body = json.loads(data)
                self.assertEqual(status, 400)
                self.assertEqual(body["error"]["type"], "invalid_request_error")
                self.assertNotIn("router error", body["error"]["message"])
                self.assertEqual(body.get("type"), "error" if path.endswith("messages") else None)


class ResponseFramingTests(unittest.TestCase):
    def relay(self, payload, *, anthropic=True, upstream_status=200,
              content_type="application/json"):
        handler = make_handler()
        handler.path = "/v1/messages" if anthropic else "/v1/chat/completions"
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        response = BytesIO(raw)
        response.status = upstream_status
        response.getheader = {"Content-Type": content_type}.get
        upstream = router.ActiveUpstream()
        result = handler._relay_fusion_response(response, "caller-model", "fusion", anthropic,
                                                 None, upstream)
        self.assertTrue(upstream.delivered)
        status, body = read_wire_response(handler)
        return result, status, body

    @staticmethod
    def sse_event(event, **fields):
        return (f"event: {event}\ndata: " + json.dumps(dict(type=event, **fields)) + "\n\n").encode()

    def test_anthropic_empty_error_precedes_complete_message_stop_frame(self):
        start = self.sse_event("message_start", message={})
        thinking = self.sse_event("content_block_delta", index=0,
                                  delta={"type": "thinking_delta", "thinking": "hidden"})
        unpaired_event = b"event: ping\n: upstream heartbeat\n\n"
        stop = self.sse_event("message_stop")
        result, status, body = self.relay(start + thinking + unpaired_event + stop,
                                          content_type="text/event-stream")
        self.assertEqual((result, status), ((200, "empty_content"), 200))
        self.assertTrue(body.startswith(start + thinking + unpaired_event))
        self.assertTrue(body.endswith(stop))
        self.assertEqual(body, start + thinking + unpaired_event + router.empty_answer_event(True) + stop)

    def test_anthropic_stream_with_visible_delta_keeps_original_frames(self):
        stream = (self.sse_event("content_block_delta", index=0,
                                 delta={"type": "text_delta", "text": "hello"})
                  + self.sse_event("message_stop"))
        self.assertEqual(self.relay(stream, content_type="text/event-stream"),
                         ((200, None), 200, stream))

    def test_non_stream_empty_answer_is_rejected_for_both_protocols(self):
        cases = [(True, {"content": []}),
                 (True, {"content": [{"type": "thinking", "thinking": "hidden"}]}),
                 (True, {"content": [{"type": "text", "text": ""}]}),
                 (False, {"choices": [{"message": {"reasoning_content": "hidden"}}]})]
        for anthropic, payload in cases:
            with self.subTest(anthropic=anthropic, payload=payload):
                result, status, data = self.relay(payload, anthropic=anthropic)
                self.assertEqual((result, status), ((502, "empty_content"), 400))
                body = json.loads(data)
                self.assertEqual(body.get("type"), "error" if anthropic else None)
                self.assertIn("no usable output", body["error"]["message"])

    def test_non_stream_visible_and_non_generation_responses_stay_successful(self):
        cases = [(True, {"content": [{"type": "text", "text": "hello"}]}),
                 (True, {"content": [{"type": "tool_use", "name": "get_time", "input": {}}]}),
                 (True, {"input_tokens": 4}),
                 (False, {"choices": [{"message": {"content": "hello"}}]}),
                 (False, {"choices": []})]
        for anthropic, payload in cases:
            with self.subTest(anthropic=anthropic, payload=payload):
                result, status, body = self.relay(payload, anthropic=anthropic)
                self.assertEqual((result, status, json.loads(body)), ((200, None), 200, payload))

    def test_anthropic_non_sse_errors_include_type_and_original_message(self):
        for anthropic, upstream_type in ((True, {}), (True, {"type": "error"}), (False, {})):
            with self.subTest(anthropic=anthropic, upstream_type=upstream_type):
                payload = {"error": {"type": "overloaded_error", "message": "try later"},
                           **upstream_type}
                result, status, body = self.relay(payload, upstream_status=503, anthropic=anthropic)
                self.assertEqual((result, status), ((503, None), 400))
                expected = {"error": {"type": "invalid_request_error", "message": "try later"}}
                if anthropic:
                    expected["type"] = "error"
                self.assertEqual(json.loads(body), expected)


class ThinkingIntentTests(unittest.TestCase):
    def translate(self, fields, effort=None):
        config = SimpleNamespace(fusion_model="fusion-model", moa_mode=None, fusion_extra={})
        return router.to_fusion_openai({"max_tokens": 8, **fields}, "deepseek", config,
                                       effort=effort).get("chat_template_kwargs", {})

    def test_explicit_thinking_survives_small_budget(self):
        for fields, effort in (({"reasoning_effort": "high"}, None),
                               ({"enable_thinking": True}, None),
                               ({"chat_template_kwargs": {"enable_thinking": True}}, None),
                               ({"thinking": {"type": "enabled"}}, None), ({}, "low")):
            with self.subTest(fields=fields, effort=effort):
                self.assertIsNot(self.translate(fields, effort).get("enable_thinking"), False)

    def test_disabled_or_implicit_thinking_still_turns_off_at_small_budget(self):
        cases = [({}, None), ({}, "none"), ({"enable_thinking": False}, None)]
        cases.extend(({"reasoning_effort": value}, None) for value in ("none", "off", "false", "0"))
        for fields, effort in cases:
            with self.subTest(fields=fields, effort=effort):
                self.assertIs(self.translate(fields, effort).get("enable_thinking"), False)


if __name__ == "__main__":
    unittest.main()
