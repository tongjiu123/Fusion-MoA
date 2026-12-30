"""Loopback and focused regression tests for the Option 2 components."""

import asyncio
import importlib.util
import io
import json
import re
import socket
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from cluster.router import d12_reasoning_shim_local as local
from cluster.router import bridge_forward as forwarder
from test_shim_audit_fixes import CHAT_PATH, CONTEXT_ERROR, loopback
from test_shim_delivered_499 import SHIMS, TIMEOUT, chunk, running, send_headers, sse_event


HERE = Path(__file__).resolve().parents[1]
PORTAL_DIR = HERE.parent / 'ops' / 'portal'
portal_spec = importlib.util.spec_from_file_location('fusion_portal', PORTAL_DIR / 'fusion_portal.py')
portal = importlib.util.module_from_spec(portal_spec)
portal_spec.loader.exec_module(portal)
LOOPBACK = '127.0.0.1'
END_CHUNKS = b'0\r\n\r\n'


@contextmanager
def upstream_server(*, get=None, post=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *_):
            pass

        def do_GET(self):
            get(self)

        def do_POST(self):
            post(self)

    with running(ThreadingHTTPServer((LOOPBACK, 0), Handler)) as server:
        yield 'http://%s:%d' % server.server_address


def reply(handler, body=b'{}', status=200):
    handler.close_connection = True
    send_headers(handler, status, 'application/json', Content_Length=len(body))
    handler.wfile.write(body)


@contextmanager
def portal_server(url, *, allowed_hosts=(), backends='', handler_class=portal.PortalHandler):
    args = SimpleNamespace(gateway=url, bridge=url, trace='', records='', api_keys=None,
                           backends=backends, allowed_host=allowed_hosts)
    config = portal.PortalConfig(args)

    class Handler(handler_class):
        pass

    Handler.config = config
    logs = []
    with patch.object(portal, 'log_line', side_effect=logs.append):
        with running(portal.PortalServer((LOOPBACK, 0), Handler)) as server:
            yield server.server_address, logs


def exchange(address, request, *, finish_writing=False):
    with socket.create_connection(address, timeout=TIMEOUT) as caller:
        caller.sendall(request)
        if finish_writing:
            caller.shutdown(socket.SHUT_WR)
        with caller.makefile('rb') as wire:
            return wire.read()


def post_request(headers, body=b'', *, close=False):
    lines = [f'POST {CHAT_PATH} HTTP/1.1', 'Host: 127.0.0.1',
             'Content-Type: application/json']
    if close:
        lines.append('Connection: close')
    lines.extend(headers)
    return ('\r\n'.join(lines) + '\r\n\r\n').encode('ascii') + body


def fetch(address, path, *, headers=None):
    client = HTTPConnection(*address, timeout=TIMEOUT)
    try:
        client.request('GET', path, headers=headers or {})
        response = client.getresponse()
        return response.status, response.getheaders(), response.read()
    finally:
        client.close()


class PortalTests(unittest.TestCase):
    def assert_status(self, wire, status):
        self.assertTrue(wire.startswith(('HTTP/1.1 %d ' % status).encode()), wire)

    def test_cli_name_key_with_bearer_and_x_api_key(self):
        servers = []
        ready = threading.Event()

        class CapturedServer(portal.PortalServer):
            def serve_forever(self, poll_interval=0.5):
                servers.append(self)
                ready.set()
                super().serve_forever(poll_interval=0.01)

        with TemporaryDirectory(dir=HERE) as directory, upstream_server(get=reply) as url:
            key = 'test-portal-key-2026'
            keys = Path(directory) / 'keys'
            keys.write_text(f'# comment\nportal:{key}\n', encoding='utf-8')
            keys.chmod(0o600)
            logs = []
            results = []
            argv = ['--port', '0', '--gateway', url, '--backends', '', '--api-keys', str(keys)]
            with patch.object(portal, 'PortalServer', CapturedServer), \
                    patch.object(portal.PortalHandler, 'config'), \
                    patch.object(portal, 'log_line', side_effect=logs.append):
                thread = threading.Thread(target=lambda: results.append(portal.main(argv)), daemon=True)
                thread.start()
                try:
                    self.assertTrue(ready.wait(TIMEOUT))
                    address = servers[0].server_address
                    for headers in ({}, {'Authorization': 'Bearer portal:' + key},
                                    {'x-api-key': 'wrong'}):
                        status, response_headers, body = fetch(address, '/v1/models', headers=headers)
                        self.assertEqual(status, 401)
                        self.assertIn(('WWW-Authenticate', 'Bearer realm="fusion-portal"'),
                                      response_headers)
                        self.assertEqual(json.loads(body)['error']['type'], 'authentication_error')
                    for headers in ({'Authorization': 'Bearer ' + key}, {'x-api-key': key}):
                        self.assertEqual(fetch(address, '/v1/models', headers=headers)[::2],
                                         (200, b'{}'))
                finally:
                    if servers:
                        servers[0].shutdown()
                    thread.join(TIMEOUT)
            self.assertEqual(results, [0])
            self.assertNotIn(key, '\n'.join(logs))

    def test_host_checks_live_and_legacy_peer_requirement(self):
        with upstream_server(get=reply) as url, portal_server(url) as (address, _):
            self.assert_status(exchange(address, b'GET /health HTTP/1.1\r\n'
                                                b'Connection: close\r\n\r\n'), 403)
            self.assert_status(exchange(address, b'GET /health HTTP/1.1\r\nHost: \r\n'
                                                b'Connection: close\r\n\r\n'), 403)
            self.assert_status(exchange(address, b'GET /health HTTP/1.1\r\nHost: other.test\r\n'
                                                b'Connection: close\r\n\r\n'), 403)
            self.assert_status(exchange(address, b'GET /health HTTP/1.0\r\n\r\n'), 200)

        handler = object.__new__(portal.PortalHandler)
        handler.headers = {}
        handler.request_version = 'HTTP/1.0'
        for peer, allowed in (('192.0.2.2', False), ('127.0.0.2', True), ('::1', True)):
            with self.subTest(peer=peer):
                handler.client_address = (peer, 4321)
                self.assertIs(handler._host_allowed(), allowed)

    def test_origin_must_match_host_with_port(self):
        with upstream_server(post=reply) as url, portal_server(
            url, allowed_hosts=('test.local', LOOPBACK)
        ) as (address, _):
            port = address[1]
            client = HTTPConnection(*address, timeout=TIMEOUT)
            try:
                cases = (
                    (f'TEST.local:{port}', f'http://test.local:{port}', 200),
                    (f'test.local:{port}', 'http://test.local', 403),
                    (f'{LOOPBACK}:{port}', f'http://{LOOPBACK}:{port % 65535 + 1}', 403),
                    (f'{LOOPBACK}:{port}', 'null', 403),
                    (f'{LOOPBACK}:{port}', None, 200),
                )
                for host, origin, expected in cases:
                    with self.subTest(host=host, origin=origin):
                        headers = {'Host': host, 'Content-Type': 'application/json'}
                        if origin is not None:
                            headers['Origin'] = origin
                        client.request('POST', CHAT_PATH, body=b'{}', headers=headers)
                        response = client.getresponse()
                        self.assertEqual(response.status, expected)
                        response.read()
            finally:
                client.close()
            legacy = (f'POST {CHAT_PATH} HTTP/1.0\r\nOrigin: http://{LOOPBACK}:{port}'
                      '\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}')
            self.assert_status(exchange(address, legacy.encode('ascii')), 403)

    def test_sse_terminal_chunk_only_for_complete_upstream(self):
        data = b'data: message\n\n'

        for framing in ('clean', 'broken_chunked', 'short_length'):
            with self.subTest(framing=framing):
                def respond(handler):
                    handler.rfile.read(int(handler.headers['Content-Length']))
                    handler.close_connection = True
                    if framing == 'short_length':
                        send_headers(handler, 200, 'text/event-stream', Content_Length=len(data) + 1)
                        handler.wfile.write(data)
                    else:
                        send_headers(handler, 200, 'text/event-stream', Transfer_Encoding='chunked')
                        handler.wfile.write(chunk(data) + (END_CHUNKS if framing == 'clean' else b''))

                with upstream_server(post=respond) as url, portal_server(url) as (address, _):
                    wire = exchange(address, post_request(['Content-Length: 2'], b'{}', close=True))
                self.assert_status(wire, 200)
                _, _, body = wire.partition(b'\r\n\r\n')
                self.assertTrue(body.startswith(chunk(data)), body)
                self.assertIs(body.endswith(END_CHUNKS), framing == 'clean')

    def test_chunk_terminator_and_trailer_bounds(self):
        proxied = []

        def echo(handler):
            proxied.append(handler.rfile.read(int(handler.headers['Content-Length'])))
            reply(handler)

        with upstream_server(post=echo) as url, portal_server(url) as (address, _):
            cases = (
                (b'2\r\n{}\r\n0\r\n' + b'X-Trailer: test\r\n' * 64 + b'\r\n', 200),
                (b'2\r\n{}\n0\r\n\r\n', 200),
                (b'2\r\n{}x\r\n0\r\n\r\n', 400),
                (b'2\r\n{}\r\n0\r\n' + b'X-Trailer: test\r\n' * 65 + b'\r\n', 400),
            )
            for body, status in cases:
                with self.subTest(body=body[:30], length=len(body)):
                    request = post_request(['Transfer-Encoding: chunked'], body, close=status == 200)
                    self.assert_status(exchange(address, request), status)
            request = post_request(['Transfer-Encoding: chunked'], b'2\r\n{}')
            result = exchange(address, request, finish_writing=True)
            if result:
                self.assert_status(result, 400)
        self.assertEqual(proxied, [b'{}', b'{}'])

    def test_invalid_upstream_request_is_400_and_exception_log_is_sanitized(self):
        with upstream_server(post=reply) as url, portal_server(url) as (address, logs):
            with patch.object(HTTPConnection, 'request', side_effect=ValueError('invalid header')):
                wire = exchange(address, post_request(['Content-Length: 2'], b'{}', close=True))
                self.assert_status(wire, 400)
                self.assertEqual(json.loads(wire.partition(b'\r\n\r\n')[2])['error']['type'],
                                 'invalid_request')
            with patch.object(portal.PortalHandler, '_route', side_effect=RuntimeError('bad\n\x1bline')):
                self.assertEqual(fetch(address, '/health')[0], 500)
            sanitized = [line for line in logs if 'RuntimeError' in line]
            self.assertEqual(len(sanitized), 1)
            self.assertIn(r'bad\x0a\x1bline', sanitized[0])
            self.assertNotIn('\n', sanitized[0])

    def test_status_single_flight_and_fresh_cache(self):
        workers = 6
        entered = threading.Barrier(workers)
        release = threading.Event()
        probed = threading.Event()
        lock = threading.Lock()
        counts = Counter()

        class AlignedHandler(portal.PortalHandler):
            def _portal_status(self):
                if self.headers.get('X-Test-Batch'):
                    entered.wait(TIMEOUT)
                return super()._portal_status()

        def probe(upstream, path, headers=None):
            with lock:
                counts[(upstream.port, path)] += 1
                if sum(counts.values()) == 5:
                    probed.set()
            release.wait(TIMEOUT)
            value = {'ok': True} if path == '/health' else {'data': [{'id': 'model'}]}
            return value, None

        url = 'http://127.0.0.1:19000'
        backends = ','.join(f'M{i}=http://127.0.0.1:{19000 + i}' for i in range(1, 5))
        with patch.object(portal, 'probe_json', side_effect=probe):
            with portal_server(url, backends=backends, handler_class=AlignedHandler) as (address, _):
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    calls = [pool.submit(fetch, address, '/portal/status',
                                         headers={'X-Test-Batch': 'yes'}) for _ in range(workers)]
                    try:
                        self.assertTrue(probed.wait(TIMEOUT))
                    finally:
                        release.set()
                    responses = [call.result(TIMEOUT) for call in calls]
                responses.append(fetch(address, '/portal/status'))
        self.assertEqual(len(counts), 5, counts)
        self.assertEqual(list(counts.values()), [1] * 5, counts)
        payloads = [(response[0], json.loads(response[2])) for response in responses]
        self.assertEqual(payloads, [payloads[0]] * len(payloads))
        self.assertEqual(payloads[0][0], 200)
        self.assertEqual(payloads[0][1]['backends']['M1']['models'], ['model'])

    def test_status_probes_share_one_deadline(self):
        release = threading.Event()

        def probe(*_):
            release.wait(TIMEOUT * 2)
            return {'ok': True}, None

        url = 'http://127.0.0.1:19000'
        backends = ','.join(f'M{i}={url}' for i in range(4))
        try:
            with patch.object(portal, 'probe_json', side_effect=probe), \
                    patch.object(portal, 'PROBE_TIMEOUT', 0.01), \
                    portal_server(url, backends=backends) as (address, _):
                status, _, raw = fetch(address, '/portal/status')
                self.assertEqual(status, 200)
                payload = json.loads(raw)
                self.assertEqual(payload['gateway']['error'], 'probe did not finish')
                self.assertTrue(all(not result['ok'] for result in payload['backends'].values()))
        finally:
            release.set()

    def test_portal_size_hint_matches_body_limit(self):
        html = (PORTAL_DIR / 'index.html').read_text(encoding='utf-8')
        limit = portal.MAX_BODY_BYTES // (1024 * 1024)
        self.assertIn(f"if (status === 413) return '请求体超过门户的 {limit} MiB 上限。';", html)

    def test_portal_failed_agent_case_resets_messages_and_tools(self):
        html = (PORTAL_DIR / 'index.html').read_text(encoding='utf-8')
        self.assertRegex(html, r'finishRun\(myRun, \{[^\n]+agentCase: !!agentCase')
        finish_run = html.split('function finishRun(r, info) {', 1)[1]
        self.assertIsNotNone(re.search(
            r'else \{\s*if \(info\.agentCase\) \{\s*convo = \[\];\s*convoTools = null;',
            finish_run,
        ))


class ForwarderTests(unittest.IsolatedAsyncioTestCase):
    async def test_half_close_expires_and_releases_both_connections(self):
        saw_eof = asyncio.Event()
        backend_finished = asyncio.Event()
        stay_open = asyncio.Event()

        async def hold_target(reader, writer):
            try:
                received = await reader.read()
                if received == b'ping':
                    saw_eof.set()
                await stay_open.wait()
            finally:
                writer.close()
                await writer.wait_closed()
                backend_finished.set()

        async with await asyncio.start_server(hold_target, LOOPBACK, 0) as target:
            with patch.object(forwarder, 'HALF_CLOSE_TIMEOUT', 0.05):
                async with await forwarder.serve(
                    LOOPBACK, 0, *target.sockets[0].getsockname()
                ) as server:
                    reader, writer = await asyncio.open_connection(*server.sockets[0].getsockname())
                    try:
                        writer.write(b'ping')
                        await writer.drain()
                        writer.write_eof()
                        await asyncio.wait_for(saw_eof.wait(), TIMEOUT)
                        self.assertEqual(await asyncio.wait_for(reader.read(1), TIMEOUT), b'')
                    finally:
                        writer.close()
                        await writer.wait_closed()
                        stay_open.set()
                        await asyncio.wait_for(backend_finished.wait(), TIMEOUT)

    async def test_capacity_rejects_excess_and_reuses_slot_after_healthy_half_close(self):
        accepted = asyncio.Queue()

        async def echo_target(reader, writer):
            try:
                accepted.put_nowait(True)
                writer.write(await reader.read())
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(echo_target, LOOPBACK, 0) as target:
            with patch.object(forwarder, 'MAX_CONNECTIONS', 1):
                async with await forwarder.serve(
                    LOOPBACK, 0, *target.sockets[0].getsockname()
                ) as server:
                    address = server.sockets[0].getsockname()
                    reader, writer = await asyncio.open_connection(*address)
                    try:
                        await asyncio.wait_for(accepted.get(), TIMEOUT)
                        excess_reader, excess_writer = await asyncio.open_connection(*address)
                        try:
                            self.assertEqual(await asyncio.wait_for(excess_reader.read(1), TIMEOUT),
                                             b'')
                            self.assertTrue(accepted.empty())
                        finally:
                            excess_writer.close()
                            await excess_writer.wait_closed()
                        writer.write(b'reply after FIN')
                        await writer.drain()
                        writer.write_eof()
                        self.assertEqual(await asyncio.wait_for(reader.read(), TIMEOUT),
                                         b'reply after FIN')
                    finally:
                        writer.close()
                        await writer.wait_closed()

                    # Downstream EOF can reach the caller just before cleanup releases the slot.
                    async def connect_after_cleanup():
                        while True:
                            reader, writer = await asyncio.open_connection(*address)
                            try:
                                writer.write(b'new connection')
                                await writer.drain()
                                writer.write_eof()
                                if await reader.read() == b'new connection':
                                    return
                            except ConnectionError:
                                pass
                            finally:
                                writer.close()
                                try:
                                    await writer.wait_closed()
                                except ConnectionError:
                                    pass
                            await asyncio.sleep(0.01)

                    await asyncio.wait_for(connect_after_cleanup(), TIMEOUT)

    async def test_write_eof_skips_closing_writers_and_ignores_expected_errors(self):
        reader = Mock(read=AsyncMock(return_value=b''))
        for closing, can_write, error in (
            (True, True, None), (False, False, None),
            (False, True, OSError()), (False, True, RuntimeError()),
        ):
            with self.subTest(closing=closing, can_write=can_write, error=error):
                writer = Mock()
                writer.can_write_eof.return_value = can_write
                writer.is_closing.return_value = closing
                writer.write_eof.side_effect = error
                await forwarder.pipe(reader, writer)
                self.assertEqual(writer.write_eof.call_count, int(can_write and not closing))

    async def test_wait_closed_aborts_on_timeout_or_oserror(self):
        connections = asyncio.Queue()

        async def accept(reader, writer):
            connections.put_nowait((reader, writer))

        async with await asyncio.start_server(accept, LOOPBACK, 0) as server:
            address = server.sockets[0].getsockname()
            for error in (asyncio.TimeoutError, OSError):
                with self.subTest(error=error):
                    reader, writer = await asyncio.open_connection(*address)
                    _, peer = await asyncio.wait_for(connections.get(), TIMEOUT)
                    try:
                        async def interrupted(coro, timeout):
                            self.assertEqual(timeout, 5.0)
                            await coro
                            raise error

                        with patch.object(writer, 'wait_closed', new=AsyncMock()) as wait, \
                                patch.object(writer.transport, 'abort', wraps=writer.transport.abort) as abort, \
                                patch.object(forwarder.asyncio, 'wait_for', new=interrupted):
                            await forwarder.wait_closed(writer)
                            wait.assert_awaited_once()
                            abort.assert_called_once_with()
                        self.assertEqual(await asyncio.wait_for(reader.read(), TIMEOUT), b'')
                    finally:
                        writer.close()
                        peer.close()
                        await asyncio.gather(writer.wait_closed(), peer.wait_closed())


@contextmanager
def shim_relay(module, respond):
    log = io.StringIO()
    finished = threading.Event()

    class ShimServer(module.ShimServer):
        def process_request_thread(self, request, address):
            try:
                super().process_request_thread(request, address)
            finally:
                finished.set()

    def post(handler):
        handler.rfile.read(int(handler.headers['Content-Length']))
        handler.close_connection = True
        respond(handler)

    with upstream_server(post=post) as url:
        settings = dict(TARGET=int(url.rsplit(':', 1)[1]), REQUEST_LOG=log, CAPTURE_DIR='')
        if module is not local:
            settings.update(TARGET_HOST=LOOPBACK, UPSTREAM_AUTH={})
        with patch.multiple(module, **settings):
            with running(ShimServer((LOOPBACK, 0), module.Shim)) as shim:
                yield shim.server_address, log, finished


class ShimTests(unittest.TestCase):
    def assert_status(self, wire, status):
        self.assertTrue(wire.startswith(('HTTP/1.1 %d ' % status).encode()), wire)

    def test_chunked_requests_are_normalized_and_strictly_bounded(self):
        valid = b'5;test=yes\r\n{"mes\r\na\r\nsages":[]}\r\n0\r\n'
        cases = (
            (valid + b'X-Trailer: ignored\r\n' * 64 + b'\r\n', 200),
            (valid + b'X-Trailer: ignored\r\n' * 65 + b'\r\n', 400),
            (b'+2\r\n{}\r\n0\r\n\r\n', 400),
            (b'0x2\r\n{}\r\n0\r\n\r\n', 400),
            (b'1_0\r\n', 400),
            (b'2\r\n{}\n0\r\n\r\n', 400),
            (b'2\n{}\r\n0\r\n\r\n', 400),
            (b'2\r\n{}xx0\r\n\r\n', 400),
            (b'10\r\n', 413),
            (b'8\r\nabcdefgh\r\n8\r\n', 413),
        )
        for module in SHIMS:
            with patch.object(module, 'MAX_REQUEST_BYTES', 15), \
                    loopback(module, lambda _: (200, b'{}')) as (address, requests, _):
                for body, status in cases:
                    with self.subTest(shim=module.__name__, body=body[:24], length=len(body)):
                        request = post_request(['Transfer-Encoding: ChUnKeD'], body, close=status == 200)
                        self.assert_status(exchange(address, request), status)
                self.assertEqual(requests, [(CHAT_PATH, {'messages': []})])

    def test_content_length_rejects_invalid_excess_and_short_body(self):
        for module in SHIMS:
            with patch.object(module, 'MAX_REQUEST_BYTES', 16), \
                    loopback(module, lambda _: (200, b'{}')) as (address, requests, _):
                cases = (('nope', 400), ('-1', 400), ('1_0', 400), ('17', 413))
                for length, status in cases:
                    with self.subTest(shim=module.__name__, length=length):
                        self.assert_status(exchange(address, post_request(
                            ['Content-Length: ' + length]
                        )), status)
                short = post_request(['Content-Length: 5'], b'{}')
                self.assert_status(exchange(address, short, finish_writing=True), 400)
                self.assertEqual(requests, [])

    def test_first_nonempty_content_is_prefixed_even_with_embedded_close_tag(self):
        deltas = ({'reasoning': 'plan'}, {'content': ''},
                  {'content': 'literal </think> in answer'}, {'content': 'continued'})
        data = b''.join(sse_event({'choices': [{'delta': delta}]}) for delta in deltas)
        data += b'data: [DONE]\n\n'

        def respond(handler):
            send_headers(handler, 200, 'text/event-stream', Content_Length=len(data))
            handler.wfile.write(data)

        for module in SHIMS:
            with self.subTest(shim=module.__name__), shim_relay(module, respond) as (address, _, done):
                body = b'{"messages":[],"stream":true}'
                wire = exchange(address, post_request([f'Content-Length: {len(body)}'], body, close=True))
                self.assert_status(wire, 200)
                events = [json.loads(line[6:]) for line in wire.splitlines()
                          if line.startswith(b'data: {')]
                actual = [event['choices'][0]['delta'] for event in events]
                self.assertEqual(actual, [
                    {'reasoning': 'plan', 'reasoning_content': 'plan'}, {'content': ''},
                    {'content': '</think>literal </think> in answer'}, {'content': 'continued'},
                ])
                self.assertTrue(wire.endswith(END_CHUNKS))
                self.assertTrue(done.wait(TIMEOUT))

    def test_thinking_off_removes_conflicting_top_level_enable(self):
        for module in SHIMS:
            for flag in (True, False, None):
                with self.subTest(shim=module.__name__, top_level=flag):
                    req = {'enable_thinking': flag, 'chat_template_kwargs': {
                        'enable_thinking': False, 'preserved': 'yes',
                    }}
                    wire, parsed = module.sanitize_thinking_conflict(json.dumps(req).encode())
                    expected = {'chat_template_kwargs': {'enable_thinking': False, 'preserved': 'yes'}}
                    self.assertEqual(parsed, expected)
                    self.assertEqual(json.loads(wire), expected)

    def test_context_overflow_clamps_every_excess_output_key(self):
        cases = (
            (40, 70, 19, 19),
            (70, 40, 19, 19),
            (40, 12, 19, 12),
        )
        for module in SHIMS:
            for tokens, completion, clamped_tokens, clamped_completion in cases:
                with self.subTest(shim=module.__name__, tokens=tokens, completion=completion):
                    req = {'messages': [], 'max_tokens': tokens, 'max_completion_tokens': completion}
                    with patch.object(module, 'true_prompt_tokens', return_value=81):
                        action, wire, _ = module.context_overflow(json.dumps(req).encode(), CONTEXT_ERROR)
                    self.assertEqual(action, 'clamp')
                    retry = json.loads(wire)
                    self.assertEqual(retry['max_tokens'], clamped_tokens)
                    self.assertEqual(retry['max_completion_tokens'], clamped_completion)

    def test_local_shim_only_parses_request_once(self):
        for body in (b'{"messages":[]}', b'invalid json'):
            with self.subTest(body=body), patch.object(
                local, '_parse_request', wraps=local._parse_request
            ) as parse, shim_relay(local, reply) as (address, _, done):
                wire = exchange(address, post_request([f'Content-Length: {len(body)}'], body, close=True))
                self.assert_status(wire, 200)
                self.assertTrue(done.wait(TIMEOUT))
                parse.assert_called_once_with(body)

    def test_upstream_truncation_is_logged_and_distinct_from_client_disconnect(self):
        partial = b': upstream prematurely closed\n'

        def respond(handler):
            send_headers(handler, 200, 'text/event-stream', Transfer_Encoding='chunked')
            handler.wfile.write(chunk(partial))

        def broken_read(response):
            raise ConnectionResetError('loopback upstream reset')

        for module in SHIMS:
            scenarios = (None, broken_read)
            for read_failure in scenarios:
                with self.subTest(shim=module.__name__, read_failure=read_failure):
                    with shim_relay(module, respond) as (address, log, done):
                        body = b'{"messages":[],"stream":true}'
                        request = post_request([f'Content-Length: {len(body)}'], body, close=True)
                        if read_failure is None:
                            wire = exchange(address, request)
                            self.assertIn(partial, wire)
                        else:
                            with patch.object(module._RelayResponse, '__iter__', read_failure):
                                wire = exchange(address, request)
                        self.assert_status(wire, 200)
                        self.assertFalse(wire.endswith(END_CHUNKS))
                        self.assertTrue(done.wait(TIMEOUT))
                        entries = list(map(json.loads, log.getvalue().splitlines()))
                    self.assertEqual([entry['event'] for entry in entries], ['start', 'end'])
                    self.assertIs(entries[-1]['truncated'], True)
                    self.assertTrue(entries[-1]['status'] == 502
                                    or entries[-1].get('note') == 'upstream_truncated')

    def test_buffered_upstream_truncation_returns_and_logs_502(self):
        for module in SHIMS:
            for status in (200, 400):
                with self.subTest(shim=module.__name__, upstream_status=status):
                    def respond(handler):
                        send_headers(handler, status, 'application/json', Content_Length=3)
                        handler.wfile.write(b'{}')

                    with shim_relay(module, respond) as (address, log, done):
                        body = b'{"messages":[]}'
                        request = post_request([f'Content-Length: {len(body)}'], body, close=True)
                        self.assert_status(exchange(address, request), 502)
                        self.assertTrue(done.wait(TIMEOUT))
                        end = json.loads(log.getvalue().splitlines()[-1])
                    self.assertEqual(end['event'], 'end')
                    self.assertEqual(end['status'], 502)
                    self.assertIs(end['truncated'], True)


if __name__ == '__main__':
    unittest.main()
