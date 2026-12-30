import http.client
import io
import json
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

from cluster.router import backup_router as router
from cluster.router import remote_engine_prober as prober
from test_kv_pressure_upgrade import RouterConfigTestCase
from test_shim_audit_fixes import CHAT_PATH, CONTEXT_ERROR
from test_shim_delivered_499 import CALLER_AUTH, SHIMS, TIMEOUT, UPSTREAM_AUTH, running, send_headers


HERE = Path(__file__).resolve().parents[1]
HEAVY_PEERS = frozenset(("node1-b", "node2-b"))


def read_environment(code, overrides):
    env = {**os.environ, **overrides}
    result = subprocess.check_output([sys.executable, "-c", code], cwd=HERE, env=env, timeout=5)
    return json.loads(result)


@patch.multiple(prober, HEAVY_PEERS=HEAVY_PEERS, STALL_SECONDS=90.0,
                STALL_SECONDS_LOW_CONCURRENCY=180.0, STALL_LOW_CONCURRENCY_MAX=3,
                STALL_SECONDS_HEAVY=300.0, STALL_HEAVY_CONCURRENCY_MAX=4)
class LaneStallTests(unittest.TestCase):
    @patch.object(prober, "STALL_SINGLE_CONCURRENCY_MAX", 0)
    def test_drains_at_lane_threshold_and_keeps_quiet_prefills_live_until_then(self):
        for name, thresholds in (("node1-a", (180, 180, 180, 90)),
                                 ("node2-b", (300, 300, 300, 300, 180))):
            for concurrency, threshold in enumerate(thresholds, 1):
                with self.subTest(peer=name, running=concurrency), tempfile.TemporaryDirectory() as directory, \
                        patch.object(prober, "say") as say:
                    state = prober.Prober(directory, {name: ("worker.test", 19420)})
                    result = {name: {"healthy": True, "metrics": (concurrency, 100.0, 20.0, 7.0, 800.0)}}
                    flag = Path(directory, "DRAIN-" + name)
                    state.step(result, now=0.0)
                    state.step(result, now=threshold - 0.01)
                    say.assert_not_called()
                    self.assertFalse(flag.exists())
                    state.step(result, now=threshold)
                    state.step(result, now=threshold + 5)
                    stall, drain = say.call_args_list
                    self.assertEqual(stall.args, ("stall_detected",))
                    self.assertEqual(stall.kwargs["stall_threshold"], threshold)
                    self.assertEqual(stall.kwargs["running"], concurrency)
                    self.assertEqual(drain.args, ("drain",))
                    self.assertEqual(drain.kwargs["reason"], "stall")
                    self.assertEqual(flag.read_text(), prober.PROBER_SENTINEL)

    @patch.multiple(prober, STALL_SECONDS_SINGLE_CONCURRENCY=450.0, STALL_SINGLE_CONCURRENCY_MAX=1)
    def test_start_event_reports_effective_thresholds_and_sorted_heavy_peers(self):
        with patch.object(prober, "Prober", return_value=Mock(peers={"node2-b": (), "node1-a": ()})), \
                patch.object(prober, "probe_all", side_effect=KeyboardInterrupt), \
                patch.object(prober, "say") as say, patch.object(prober, "STALL_SECONDS", 350.0):
            with self.assertRaises(KeyboardInterrupt):
                prober.main()
            say.assert_called_once_with(
                "start", peers=["node1-a", "node2-b"], interval=prober.INTERVAL, path=prober.PATH,
                stall_seconds=350.0, stall_threshold=350.0, stall_threshold_low_concurrency=350.0,
                stall_low_concurrency_max=3, tracks_iteration_tokens=True,
                heavy_peers=sorted(HEAVY_PEERS), stall_threshold_heavy=350.0,
                stall_heavy_concurrency_max=4, stall_threshold_single_concurrency=450.0,
                stall_single_concurrency_max=1,
            )

    def test_heavy_peer_environment_overrides_and_empty_list(self):
        code = """
import json
import remote_engine_prober as p
prober = p.Prober(peers={})
print(json.dumps([sorted(p.HEAVY_PEERS), p.STALL_SECONDS_HEAVY, p.STALL_HEAVY_CONCURRENCY_MAX,
                  [prober._stall_threshold('custom', running) for running in (3, 5, 6)],
                  prober._stall_threshold('node2-b', 4)]))
"""
        overrides = {"PROBER_STALL_SECONDS": "90", "PROBER_STALL_LOW_CONCURRENCY_MAX": "3",
                     "PROBER_STALL_SECONDS_LOW_CONCURRENCY": "180", "PROBER_STALL_SECONDS_HEAVY": "415.5",
                     "PROBER_STALL_HEAVY_CONCURRENCY_MAX": "5"}
        for names, peers, thresholds in (
            (" custom, ,other,custom ", ["custom", "other"], [415.5, 415.5, 180.0]),
            ("", [], [180.0, 90.0, 90.0]),
        ):
            with self.subTest(names=names):
                self.assertEqual(read_environment(code, {**overrides, "PROBER_HEAVY_PEERS": names}),
                                 [peers, 415.5, 5, thresholds, 90.0])


@patch.multiple(router, AFFINITY_WEIGHTED_LEAD=24.0, AFFINITY_WEIGHTED_MIN_RAW_DEPTH=2.0,
                AFFINITY_QUEUE_LEAD_HEAVY=6.0, HEAVY_LANE_SPILL_LEAD=5.0)
class WeightedStickyTests(RouterConfigTestCase):
    def setUp(self):
        self.config = self.make_config([{"name": name} for name in ("sticky", "sibling", "fast")])
        self.sticky, self.sibling, self.fast = self.config.fusion_peers
        self.config.heavy_lane_peers = frozenset((self.sticky.name, self.sibling.name))
        for peer in self.config.fusion_peers:
            peer._remote_load = Mock(return_value=0.0)

    def order_giant(self, **kwargs):
        self.config.remember_peer("chat", self.sticky.name)
        return self.config.peer_order("chat", is_giant=True, request_bytes=1_000_000, **kwargs)

    def test_sequential_turns_keep_sticky_below_minimum_raw_depth(self):
        for raw_depth in (0.0, 1.0):
            with self.subTest(raw_depth=raw_depth), \
                    patch.object(self.sticky, "_blend", return_value=(raw_depth, 30.0)):
                peers, loads = self.order_giant()
                self.assertEqual(peers, [self.sticky, self.sibling, self.fast])
                self.assertEqual(loads, [30.0, 0.0, 0.0])

    def test_concurrent_giant_reservations_escape_to_idle_heavy_sibling(self):
        self.assertIs(self.order_giant(reserve_weight=16.0)[0][0], self.sticky)
        self.assertIs(self.order_giant(reserve_weight=16.0)[0][0], self.sticky)
        raw_loads = {}
        peers, loads = self.order_giant(raw_loads=raw_loads, reserve_weight=16.0)
        self.assertEqual(peers, [self.sibling, self.fast, self.sticky])
        self.assertEqual(loads, [0.0, 0.0, 34.0])
        self.assertEqual(raw_loads, {"sticky": 2.0, "sibling": 0.0, "fast": 0.0})
        self.assertEqual(self.sibling.inflight_giants(), 1)
        self.assertEqual(self.config.recall_peer("chat"), self.sibling.name)

    def test_similarly_loaded_heavy_sibling_prevents_escape_to_idle_fast_lane(self):
        for sibling_weight in (34.0, 32.0):
            with self.subTest(sibling_weight=sibling_weight), \
                    patch.object(self.sticky, "_blend", return_value=(2.0, 34.0)), \
                    patch.object(self.sibling, "_blend", return_value=(2.0, sibling_weight)):
                self.assertEqual(self.order_giant()[0], [self.sticky, self.fast, self.sibling])

    def test_pool_fallback_when_heavy_sibling_is_drained_or_unreadable(self):
        self.sticky.enter(16.0, is_giant=True)
        self.sticky.enter(16.0, is_giant=True)
        with patch.object(self.sibling, "draining", return_value=True):
            self.assertEqual(self.order_giant()[0], [self.fast, self.sticky])
        self.sibling._remote_load.return_value = None
        self.assertEqual(self.order_giant()[0], [self.fast, self.sticky, self.sibling])
        self.fast._remote_load.return_value = None
        self.assertIs(self.order_giant()[0][0], self.sticky)

    def test_weighted_gap_escape_is_inclusive(self):
        for weight, expected in ((23.9, self.sticky), (24.0, self.sibling)):
            with self.subTest(weight=weight), patch.object(self.sticky, "_blend", return_value=(2.0, weight)):
                self.assertIs(self.order_giant()[0][0], expected)

    def test_nonpositive_weighted_lead_disables_escape(self):
        self.sticky.enter(16.0, is_giant=True)
        self.sticky.enter(16.0, is_giant=True)
        for lead in (0.0, -1.0):
            with self.subTest(lead=lead), patch.object(router, "AFFINITY_WEIGHTED_LEAD", lead):
                self.assertIs(self.order_giant()[0][0], self.sticky)

    def test_missing_weighted_loads_preserve_existing_affinity(self):
        for kwargs in ({}, {"weighted_loads": [None, 0.0, 0.0]},
                       {"weighted_loads": [34.0, None, None]}):
            with self.subTest(kwargs=kwargs):
                order = self.config._order_by_load(
                    self.config.fusion_peers, [34.0, 0.0, 5.0], None, sticky=self.sticky.name,
                    raw_depths=[2.0, 0.0, 0.0], **kwargs,
                )
                self.assertEqual(order, [0, 1, 2])

    def test_weighted_affinity_environment_overrides_and_depth_floor(self):
        code = """
import json
import backup_router as r
print(json.dumps([r.AFFINITY_WEIGHTED_LEAD, r.AFFINITY_WEIGHTED_MIN_RAW_DEPTH]))
"""
        for depth, expected in (("2.5", [0.0, 2.5]), ("-1", [0.0, 0.0])):
            with self.subTest(depth=depth):
                overrides = {"ROUTER_AFFINITY_WEIGHTED_LEAD": "0",
                             "ROUTER_AFFINITY_WEIGHTED_MIN_RAW_DEPTH": depth}
                self.assertEqual(read_environment(code, overrides), expected)


class ShimUpstreamUnavailableTests(unittest.TestCase):
    chat_body = b'{"messages":[],"max_tokens":40}'

    @contextmanager
    def shim(self, module, target, *, wait_after_headers=False):
        request_finished = threading.Event()
        log = io.StringIO()
        handle_error = Mock()
        test = self

        class Shim(module.Shim):
            def end_headers(self):
                super().end_headers()
                if wait_after_headers:
                    readable, _, _ = select.select([self.connection], [], [], TIMEOUT)
                    test.assertTrue(readable, 'caller did not reset before response body')

        class Server(module.ShimServer):
            def process_request_thread(self, request, address):
                try:
                    super().process_request_thread(request, address)
                finally:
                    request_finished.set()

        settings = {'TARGET': target, 'CAPTURE_DIR': '', 'REQUEST_LOG': log,
                    'CALLER_READ_TIMEOUT': TIMEOUT}
        if module is SHIMS[1]:
            settings.update(TARGET_HOST='127.0.0.1', UPSTREAM_AUTH={'Authorization': UPSTREAM_AUTH})
        server = Server(('127.0.0.1', 0), Shim)
        server.handle_error = handle_error
        with patch.multiple(module, **settings), running(server):
            yield server.server_address, log
            self.assertTrue(request_finished.wait(TIMEOUT), 'shim request did not finish')
        handle_error.assert_not_called()

    @contextmanager
    def upstream(self, respond):
        handle_error = Mock()

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                self.close_connection = True
                respond(self, json.loads(body))

            def log_message(self, fmt, *args):
                pass

        server = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        server.handle_error = handle_error
        with running(server):
            yield server.server_port
        handle_error.assert_not_called()

    def send_chat(self, caller):
        caller.sendall((
            f'POST {CHAT_PATH} HTTP/1.1\r\nHost: loopback\r\n'
            f'Content-Type: application/json\r\nContent-Length: {len(self.chat_body)}\r\n\r\n'
        ).encode() + self.chat_body)

    def assert_unavailable(self, address, method, path, body, exception_name):
        connection = http.client.HTTPConnection(*address, timeout=TIMEOUT)
        try:
            connection.request(method, path, body=body, headers={'Authorization': CALLER_AUTH})
            with connection.getresponse() as response:
                self.assertEqual((response.status, response.reason), (502, 'Bad Gateway'))
                self.assertEqual(response.getheader('Content-Type'), 'application/json')
                self.assertEqual(response.getheader('Connection'), 'close')
                self.assertTrue(response.will_close)
                payload = response.read()
                self.assertEqual(int(response.getheader('Content-Length')), len(payload))
        finally:
            connection.close()
        error = json.loads(payload)['error']
        self.assertEqual(error['type'], 'upstream_unavailable')
        self.assertIn(exception_name, error['message'])
        self.assertNotIn(UPSTREAM_AUTH, error['message'])
        self.assertNotIn(CALLER_AUTH, error['message'])

    def assert_chat_log(self, log, status, note, *, max_tokens=40):
        start, end = (json.loads(line) for line in log.getvalue().splitlines())
        self.assertEqual((start['event'], end['event']), ('start', 'end'))
        self.assertEqual(start['seq'], end['seq'])
        self.assertEqual(start['max_tokens'], max_tokens)
        self.assertEqual((end['status'], end['note'], end['usage']), (status, note, None))

    def test_closed_port_returns_json_502_and_only_chat_is_logged(self):
        routes = (('POST', CHAT_PATH, self.chat_body), ('GET', '/v1/models', None),
                  ('GET', '/health', None), ('POST', '/tokenize', self.chat_body))
        for module in SHIMS:
            for method, path, body in routes:
                with self.subTest(shim=module.__name__, path=path):
                    with socket.socket() as reserved:
                        reserved.bind(('127.0.0.1', 0))
                        with self.shim(module, reserved.getsockname()[1]) as (address, log):
                            reserved.close()
                            self.assert_unavailable(address, method, path, body,
                                                    'ConnectionRefusedError')
                    if path == CHAT_PATH:
                        self.assert_chat_log(log, 502, 'upstream_unavailable')
                    else:
                        self.assertEqual(log.getvalue(), '')

    def test_upstream_disconnect_or_reset_before_headers_returns_json_502(self):
        for module in SHIMS:
            for reset in (False, True):
                with self.subTest(shim=module.__name__, reset=reset):
                    def respond(handler, request):
                        if reset:
                            handler.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                                          struct.pack('ii', 1, 0))
                            # Close before socketserver can send its normal shutdown FIN.
                            handler.rfile.close()
                            handler.connection.close()

                    with self.upstream(respond) as port:
                        with self.shim(module, port) as (address, log):
                            message = 'ConnectionResetError' if reset else 'RemoteDisconnected'
                            self.assert_unavailable(address, 'POST', CHAT_PATH, self.chat_body,
                                                    message)
                    self.assert_chat_log(log, 502, 'upstream_unavailable')

    def test_invalid_upstream_status_keeps_credentials_out_of_error_and_logs(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                body = b'{"messages":1}'

                def respond(handler, request):
                    handler.wfile.write((handler.headers['Authorization'] + '\r\n').encode())

                with self.upstream(respond) as port:
                    with self.shim(module, port) as (address, log):
                        self.assert_unavailable(address, 'POST', CHAT_PATH, body, 'BadStatusLine')
                start, end = (json.loads(line) for line in log.getvalue().splitlines())
                self.assertEqual((start['event'], end['event']), ('start', 'end'))
                self.assertEqual(start['seq'], end['seq'])
                self.assertEqual(start['bytes'], len(body))
                self.assertEqual((end['status'], end['note'], end['usage']),
                                 (502, 'upstream_unavailable', None))
                self.assertNotIn(UPSTREAM_AUTH, log.getvalue())
                self.assertNotIn(CALLER_AUTH, log.getvalue())

    def test_upstream_dies_before_headers_on_context_clamp_retry(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                requests = []

                def respond(handler, request):
                    requests.append((handler.path, request))
                    if len(requests) == 1:
                        status, payload = 400, CONTEXT_ERROR
                    elif handler.path == '/tokenize':
                        status, payload = 200, b'{"count":81}'
                    else:
                        return
                    send_headers(handler, status, 'application/json', Content_Length=len(payload))
                    handler.wfile.write(payload)

                with self.upstream(respond) as port:
                    with self.shim(module, port) as (address, log):
                        self.assert_unavailable(address, 'POST', CHAT_PATH, self.chat_body,
                                                'RemoteDisconnected')
                self.assertEqual([path for path, _ in requests], [CHAT_PATH, '/tokenize', CHAT_PATH])
                self.assertEqual(requests[-1][1]['max_tokens'], 19)
                self.assert_chat_log(log, 502, 'upstream_unavailable', max_tokens=19)

    def test_caller_disconnect_before_upstream_headers_logs_499(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                upstream_received = threading.Event()
                upstream_cancelled = threading.Event()

                def respond(handler, request):
                    upstream_received.set()
                    handler.connection.settimeout(TIMEOUT)
                    self.assertEqual(handler.connection.recv(1), b'')
                    upstream_cancelled.set()

                with self.upstream(respond) as port:
                    with self.shim(module, port) as (address, log):
                        with socket.create_connection(address, timeout=TIMEOUT) as caller:
                            self.send_chat(caller)
                            self.assertTrue(upstream_received.wait(TIMEOUT))
                            caller.shutdown(socket.SHUT_WR)
                            self.assertEqual(caller.recv(1), b'')
                        self.assertTrue(upstream_cancelled.wait(TIMEOUT))
                self.assert_chat_log(log, 499, 'gateway_gone')

    def test_caller_resets_after_502_headers_logs_499(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                with socket.socket() as reserved:
                    reserved.bind(('127.0.0.1', 0))
                    with self.shim(module, reserved.getsockname()[1],
                                   wait_after_headers=True) as (address, log):
                        reserved.close()
                        with socket.create_connection(address, timeout=TIMEOUT) as caller:
                            self.send_chat(caller)
                            with http.client.HTTPResponse(caller, method='POST') as response:
                                response.begin()
                                self.assertEqual(response.status, 502)
                                caller.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                                                  struct.pack('ii', 1, 0))
                self.assert_chat_log(log, 499, 'gateway_gone')


if __name__ == "__main__":
    unittest.main()
