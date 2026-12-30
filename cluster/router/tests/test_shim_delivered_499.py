import io
import json
import select
import socket
import struct
import threading
import traceback
import unittest
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cluster.router import d12_reasoning_shim_local as local
from cluster.router import d12_reasoning_shim_remote as remote


SHIMS = (local, remote)
TIMEOUT = 3
USAGE = {'prompt_tokens': 9, 'completion_tokens': 4, 'total_tokens': 13}
DONE = b'data: [DONE]\n'
END_CHUNKS = b'0\r\n\r\n'
CALLER_AUTH = 'Bearer caller-key'
UPSTREAM_AUTH = 'Bearer upstream-key'


def sse_event(payload):
    return b'data: ' + json.dumps(payload).encode() + b'\n\n'


STREAM_CONTENT = (
    sse_event({'choices': [{'delta': {'reasoning': 'plan'}}]})
    + sse_event({'choices': [{'delta': {'content': 'answer'}}]})
    + sse_event({'choices': [], 'usage': USAGE})
)


def chunk(data):
    return b'%x\r\n%s\r\n' % (len(data), data)


def send_headers(handler, status, content_type, **headers):
    handler.send_response(status)
    handler.send_header('Content-Type', content_type)
    for key, value in headers.items():
        handler.send_header(key.replace('_', '-'), str(value))
    handler.end_headers()


@contextmanager
def running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


class InterceptWrite:
    def __init__(self, output, target, *, before_write=None, after_flush=None):
        self.output = output
        self.target = target
        self.before_write = before_write
        self.after_flush = after_flush
        self.pending = False

    def write(self, data):
        if data == self.target:
            if self.before_write is not None:
                self.before_write()
            self.pending = self.after_flush is not None
        return self.output.write(data)

    def flush(self):
        self.output.flush()
        if self.pending:
            self.pending = False
            self.after_flush()

    def __getattr__(self, name):
        return getattr(self.output, name)


class ShimDeliveryTests(unittest.TestCase):
    @contextmanager
    def relay(self, module, respond, *, pause_after_flush=None, pause_before_write=None):
        test = self
        errors = []
        shim_finished = threading.Event()
        watched_disconnects = []

        def record_error(request, address):
            errors.append(traceback.format_exc())

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                self.close_connection = True
                respond(self)

            def log_message(self, fmt, *args):
                pass

        class Shim(module.Shim):
            def setup(self):
                super().setup()
                if pause_after_flush is not None:
                    self.watcher_finished = threading.Event()
                    self.wfile = InterceptWrite(self.wfile, pause_after_flush, after_flush=self.after_flush)
                if pause_before_write is not None:
                    self.wfile = InterceptWrite(self.wfile, pause_before_write,
                                                before_write=self.wait_for_reset)

            def watch_caller(self, conn, done, upstream_socket=None):
                if pause_before_write is not None:
                    # Expose the write-side failure before the watcher can mark the caller gone.
                    done.wait()
                try:
                    super().watch_caller(conn, done, upstream_socket)
                finally:
                    if pause_after_flush is not None:
                        self.watcher_finished.set()

            def after_flush(self):
                # Let the real FIN reach watch_caller before relay records delivery.
                test.assertTrue(self.watcher_finished.wait(TIMEOUT), 'watcher missed caller FIN')
                watched_disconnects.append(self.caller_gone)

            def wait_for_reset(self):
                readable, _, _ = select.select([self.connection], [], [], TIMEOUT)
                test.assertTrue(readable, 'caller socket did not reset before the write')

        class ShimServer(module.ShimServer):
            def process_request_thread(self, request, address):
                try:
                    super().process_request_thread(request, address)
                finally:
                    shim_finished.set()

        result = {}
        with ExitStack() as stack:
            directory = Path(stack.enter_context(TemporaryDirectory()))
            upstream = stack.enter_context(running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)))
            shim = stack.enter_context(running(ShimServer(('127.0.0.1', 0), Shim)))
            upstream.handle_error = shim.handle_error = record_error
            logfile = ('d12-requests.jsonl' if module is local
                       else 'd12-requests-%d.jsonl' % shim.server_port)
            path = directory / logfile
            log = stack.enter_context(path.open('w', encoding='utf-8'))
            config = {'TARGET': upstream.server_port, 'REQUEST_LOG': log,
                      'CAPTURE_DIR': str(directory / 'captures')}
            if module is remote:
                config.update(TARGET_HOST='127.0.0.1', UPSTREAM_AUTH={'Authorization': UPSTREAM_AUTH})
            stack.enter_context(patch.multiple(module, **config))

            yield shim.server_address, result

            self.assertTrue(shim_finished.wait(TIMEOUT), 'shim request did not finish')
            self.assertFalse(errors, '\n'.join(errors))
            self.assertTrue(module.flush_captures(TIMEOUT), 'shim captures did not finish')
            records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            result['end'] = [record for record in records if record['event'] == 'end']
            result['meta'] = sorted((json.loads(path.read_text(encoding='utf-8'))
                                     for path in directory.rglob('*.meta.json')),
                                    key=lambda meta: meta['seq'])
            result['watched_disconnects'] = watched_disconnects

    def request(self, sock, *, stream):
        payload = json.dumps({'messages': [{'role': 'user', 'content': 'Hello'}],
                              'stream': stream}).encode()
        headers = (
            'POST /v1/chat/completions HTTP/1.1\r\n'
            f'Host: loopback\r\nAuthorization: {CALLER_AUTH}\r\n'
            f'Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n\r\n'
        )
        sock.sendall(headers.encode() + payload)

    @contextmanager
    def caller(self, address, *, stream=True):
        with socket.create_connection(address, timeout=TIMEOUT) as sock, sock.makefile('rb') as wire:
            self.request(sock, stream=stream)
            yield sock, wire

    def headers(self, wire, expected_status):
        version, status, _ = wire.readline().split(maxsplit=2)
        self.assertEqual(version, b'HTTP/1.1')
        self.assertEqual(int(status), expected_status)
        headers = {}
        for line in iter(wire.readline, b'\r\n'):
            self.assertTrue(line, 'incomplete response headers')
            key, value = line.split(b':', 1)
            headers[key.lower()] = value.strip()
        return headers

    def read_chunk(self, wire):
        framing = wire.readline()
        self.assertTrue(framing.endswith(b'\r\n'), f'incomplete chunk header {framing!r}')
        size = int(framing, 16)
        data = wire.read(size)
        self.assertEqual(len(data), size)
        self.assertEqual(wire.read(2), b'\r\n')
        return data

    def assert_rewritten_stream(self, content):
        lines = content.splitlines()
        events = [json.loads(line[6:]) for line in lines if line.startswith(b'data: {')]
        self.assertEqual(events, [
            {'choices': [{'delta': {'reasoning': 'plan', 'reasoning_content': 'plan'}}]},
            {'choices': [{'delta': {'content': '</think>answer'}}]},
            {'choices': [], 'usage': USAGE},
        ])

    def read_through_done(self, wire):
        self.assertEqual(self.headers(wire, 200)[b'transfer-encoding'], b'chunked')
        content = io.BytesIO()
        while True:
            line = self.read_chunk(wire)
            if line == DONE:
                self.assert_rewritten_stream(content.getvalue())
                return
            self.assertTrue(line, 'stream ended before [DONE]')
            content.write(line)

    def assert_delivery(self, result, status, caller_gone, usage=None, *, count=1):
        self.assertEqual(len(result['end']), count)
        self.assertEqual(len(result['meta']), count)
        for entry, meta in zip(result['end'], result['meta']):
            self.assertEqual(entry['status'], status)
            self.assertEqual(entry['usage'], usage)
            self.assertEqual(meta['seq'], entry['seq'])
            self.assertEqual(meta['status'], status)
            self.assertIs(meta['caller_gone'], caller_gone)
            self.assertEqual(meta['usage'], usage)

    def assert_upstream_cancelled(self, upstream):
        readable, _, _ = select.select([upstream.connection], [], [], TIMEOUT)
        self.assertTrue(readable, 'shim left the upstream socket open')
        try:
            self.assertEqual(upstream.connection.recv(1), b'')
        except ConnectionResetError:
            pass

    def check_close_after_done(self, *, read_blank):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                closed = threading.Event()

                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(STREAM_CONTENT + DONE + (b'\n' if read_blank else b'')))
                    self.assertTrue(closed.wait(TIMEOUT), 'caller did not close after [DONE]')
                    # Keep EOF (and optionally the blank line) behind the caller's close.
                    readable, _, _ = select.select([upstream.connection], [], [], 0.12)
                    self.assertFalse(readable, 'caller close after [DONE] cancelled upstream')
                    if not read_blank:
                        upstream.wfile.write(chunk(b'\n'))
                    upstream.wfile.write(END_CHUNKS)

                with self.relay(module, respond) as (address, result):
                    try:
                        with self.caller(address) as (_, wire):
                            self.read_through_done(wire)
                            if read_blank:
                                self.assertEqual(self.read_chunk(wire), b'\n')
                    finally:
                        closed.set()
                self.assert_delivery(result, 200, False, USAGE)

    def test_gateway_break_after_done_and_blank_before_eof(self):
        self.check_close_after_done(read_blank=True)

    def test_close_after_done_before_blank(self):
        self.check_close_after_done(read_blank=False)

    def test_full_done_stream_preserves_keep_alive_and_remote_auth(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                def respond(upstream):
                    expected = UPSTREAM_AUTH if module is remote else CALLER_AUTH
                    self.assertEqual(upstream.headers.get_all('Authorization'), [expected])
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(STREAM_CONTENT + DONE + b'\n') + END_CHUNKS)

                with self.relay(module, respond) as (address, result):
                    with self.caller(address) as (sock, wire):
                        self.read_through_done(wire)
                        self.assertEqual(self.read_chunk(wire), b'\n')
                        self.assertEqual(self.read_chunk(wire), b'')
                        self.request(sock, stream=True)
                        self.read_through_done(wire)
                        self.assertEqual(self.read_chunk(wire), b'\n')
                        self.assertEqual(self.read_chunk(wire), b'')
                self.assert_delivery(result, 200, False, USAGE, count=2)

    def test_clean_sse_eof_without_done_wins_post_flush_race(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(STREAM_CONTENT) + END_CHUNKS)

                with self.relay(module, respond, pause_after_flush=END_CHUNKS) as (address, result):
                    with self.caller(address) as (_, wire):
                        self.assertEqual(self.headers(wire, 200)[b'transfer-encoding'], b'chunked')
                        self.assert_rewritten_stream(b''.join(iter(lambda: self.read_chunk(wire), b'')))
                self.assertEqual(result['watched_disconnects'], [True])
                self.assert_delivery(result, 200, False, USAGE)

    def test_close_after_content_length_wins_post_flush_race(self):
        for module in SHIMS:
            for status, payload, usage in ((200, {'usage': USAGE, 'choices': []}, USAGE),
                                           (400, {'error': {'message': 'Bad request'}}, None)):
                with self.subTest(shim=module.__name__, status=status):
                    body = json.dumps(payload).encode()

                    def respond(upstream):
                        send_headers(upstream, status, 'application/json', Content_Length=len(body))
                        upstream.wfile.write(body)

                    with self.relay(module, respond, pause_after_flush=body) as (address, result):
                        with self.caller(address, stream=False) as (_, wire):
                            headers = self.headers(wire, status)
                            self.assertEqual(wire.read(int(headers[b'content-length'])), body)
                    self.assertEqual(result['watched_disconnects'], [True])
                    self.assert_delivery(result, status, False, usage)

    def test_midstream_close_cancels_upstream_and_logs_499(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                cancelled = threading.Event()

                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(b'data: {"choices":[{"delta":{"reasoning":"plan"}}]}\n'))
                    self.assert_upstream_cancelled(upstream)
                    cancelled.set()

                with self.relay(module, respond) as (address, result):
                    with self.caller(address) as (_, wire):
                        self.headers(wire, 200)
                        line = self.read_chunk(wire)
                        self.assertEqual(json.loads(line[6:])['choices'][0]['delta']['reasoning'], 'plan')
                    self.assertTrue(cancelled.wait(TIMEOUT), 'upstream did not observe cancellation')
                self.assert_delivery(result, 499, True)

    def reset_on_close(self, sock):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))

    def test_sse_write_failure_before_done_logs_499(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                first = b': first\n'
                second = b': second\n'
                cancelled = threading.Event()

                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(first + second))
                    self.assert_upstream_cancelled(upstream)
                    cancelled.set()

                with self.relay(module, respond, pause_before_write=chunk(second)) as (address, result):
                    with self.caller(address) as (sock, wire):
                        self.headers(wire, 200)
                        self.assertEqual(self.read_chunk(wire), first)
                        self.reset_on_close(sock)
                    self.assertTrue(cancelled.wait(TIMEOUT), 'upstream did not observe cancellation')
                self.assert_delivery(result, 499, True)

    def test_sse_write_failure_after_done_keeps_upstream_status(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(STREAM_CONTENT + DONE + b'\n') + END_CHUNKS)

                with self.relay(module, respond, pause_before_write=END_CHUNKS) as (address, result):
                    with self.caller(address) as (sock, wire):
                        self.read_through_done(wire)
                        self.assertEqual(self.read_chunk(wire), b'\n')
                        self.reset_on_close(sock)
                self.assert_delivery(result, 200, False, USAGE)

    def test_truncated_upstream_stream_has_no_downstream_terminator(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                partial = b': upstream will close without [DONE] or the zero chunk\n'

                def respond(upstream):
                    send_headers(upstream, 200, 'text/event-stream', Transfer_Encoding='chunked')
                    upstream.wfile.write(chunk(partial))

                with self.relay(module, respond) as (address, result):
                    with self.caller(address) as (_, wire):
                        self.headers(wire, 200)
                        self.assertEqual(self.read_chunk(wire), partial)
                        self.assertEqual(wire.read(1), b'')
                self.assert_delivery(result, 200, False)

    def test_non_streaming_body_write_failure_logs_499(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                body = json.dumps({'usage': USAGE, 'choices': []}).encode()

                def respond(upstream):
                    send_headers(upstream, 200, 'application/json', Content_Length=len(body))
                    upstream.wfile.write(body)

                with self.relay(module, respond, pause_before_write=body) as (address, result):
                    with self.caller(address, stream=False) as (sock, wire):
                        headers = self.headers(wire, 200)
                        self.assertEqual(int(headers[b'content-length']), len(body))
                        self.reset_on_close(sock)
                self.assert_delivery(result, 499, True, USAGE)

    def test_close_during_upstream_body_cancels_non_streaming_response(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                body_started = threading.Event()
                cancelled = threading.Event()

                def respond(upstream):
                    send_headers(upstream, 200, 'application/json', Content_Length=500)
                    upstream.wfile.write(b'{"choices":')
                    body_started.set()
                    self.assert_upstream_cancelled(upstream)
                    cancelled.set()

                with self.relay(module, respond) as (address, result):
                    with self.caller(address, stream=False):
                        self.assertTrue(body_started.wait(TIMEOUT), 'upstream did not start body')
                    self.assertTrue(cancelled.wait(TIMEOUT), 'upstream did not observe cancellation')
                self.assert_delivery(result, 499, True)

    def test_close_before_headers_cancels_upstream_and_logs_gateway_gone(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                request_seen = threading.Event()
                cancelled = threading.Event()

                def respond(upstream):
                    request_seen.set()
                    self.assert_upstream_cancelled(upstream)
                    cancelled.set()

                with self.relay(module, respond) as (address, result):
                    with self.caller(address):
                        self.assertTrue(request_seen.wait(TIMEOUT), 'upstream did not receive request')
                    self.assertTrue(cancelled.wait(TIMEOUT), 'upstream did not observe cancellation')
                self.assertEqual(len(result['end']), 1)
                self.assertEqual(result['end'][0]['status'], 499)
                self.assertEqual(result['end'][0]['note'], 'gateway_gone')


if __name__ == '__main__':
    unittest.main()
