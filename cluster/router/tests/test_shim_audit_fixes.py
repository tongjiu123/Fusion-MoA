import http.client
import io
import json
import os
import runpy
import socket
import threading
import traceback
import unittest
from contextlib import contextmanager, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cluster.router import d12_reasoning_shim_local as local
from cluster.router import d12_reasoning_shim_remote as remote
from test_shim_delivered_499 import SHIMS, TIMEOUT, running, send_headers


CHAT_PATH = '/v1/chat/completions'
CONTEXT_ERROR = json.dumps({'error': {'message': (
    "This model's maximum context length is 100 tokens. However, you requested "
    "40 output tokens and your prompt contains at least 66 input tokens."
)}}).encode()


@contextmanager
def loopback(module, respond, *, read_timeout=TIMEOUT, caller_gone=None, capture_dir=''):
    requests = []
    errors = []
    request_log = io.StringIO()

    class Upstream(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            requests.append((self.path, json.loads(body)))
            self.close_connection = True
            status, response = respond(self.path)
            send_headers(self, status, 'application/json', Content_Length=len(response))
            self.wfile.write(response)

        def log_message(self, fmt, *args):
            pass

    class Shim(module.Shim):
        def watch_caller(self, conn, done, upstream_socket=None):
            super().watch_caller(conn, done, upstream_socket)
            if caller_gone is not None and self.caller_gone:
                caller_gone.set()

    def record_error(request, address):
        errors.append(traceback.format_exc())

    with running(ThreadingHTTPServer(('127.0.0.1', 0), Upstream)) as upstream:
        settings = {'LISTEN': None, 'TARGET': upstream.server_port, 'CAPTURE_DIR': capture_dir,
                    'REQUEST_LOG': request_log, 'CALLER_READ_TIMEOUT': read_timeout}
        if module is remote:
            settings.update(TARGET_HOST='127.0.0.1', UPSTREAM_AUTH={})
        with patch.multiple(module, **settings):
            with running(module.ShimServer(('127.0.0.1', 0), Shim)) as shim:
                upstream.handle_error = shim.handle_error = record_error
                yield shim.server_address, requests, request_log
    if errors:
        raise AssertionError('\n'.join(errors))


class ShimAuditTests(unittest.TestCase):
    def test_capture_names_distinguish_ports_with_legacy_fallback(self):
        for module in SHIMS:
            for port, stem in ((19401, '180512-19401-00001'),
                               (19402, '180512-19402-00001'),
                               (None, '180512-00001')):
                with self.subTest(shim=module.__name__, port=port):
                    with patch.multiple(module, CAPTURE_DIR='captures', LISTEN=port):
                        base = module.capture_base(1, 18 * 3600 + 5 * 60 + 12)
                    self.assertEqual(Path(base), Path('captures', '1970-01-01', stem))

    def test_context_retry_reclamps_both_budgets_and_keeps_other_values(self):
        cases = (
            ('max_tokens', 81, 39, 20, 9, 9),
            ('max_completion_tokens', 99, 39, 20, 1, 1),
            ('max_tokens', 81, 2, 3, 2, 3),
            ('max_completion_tokens', 81, True, '20', True, '20'),
            ('max_tokens', 81, -1, 0, -1, 0),
        )
        for module in SHIMS:
            for key, prompt, top, nested, expected_top, expected_nested in cases:
                with self.subTest(shim=module.__name__, key=key, prompt=prompt,
                                  top=top, nested=nested):
                    body = json.dumps({
                        'messages': [], key: 40, 'thinking_token_budget': top,
                        'chat_template_kwargs': {'thinking_token_budget': nested},
                    }).encode()
                    with patch.object(module, 'true_prompt_tokens', return_value=prompt):
                        action, payload, info = module.context_overflow(body, CONTEXT_ERROR)
                    clamped = json.loads(payload)
                    self.assertEqual(action, 'clamp')
                    self.assertEqual((info['field'], clamped[key]), (key, 100 - prompt))
                    self.assertEqual(clamped['thinking_token_budget'], expected_top)
                    self.assertIs(type(clamped['thinking_token_budget']), type(expected_top))
                    self.assertEqual(clamped['chat_template_kwargs']['thinking_token_budget'],
                                     expected_nested)

    def test_context_retry_sends_reclamped_budgets_to_upstream(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                tokenize_complete = threading.Event()

                def respond(path):
                    if path == '/tokenize':
                        tokenize_complete.set()
                        return 200, b'{"count":81}'
                    if not tokenize_complete.is_set():
                        return 400, CONTEXT_ERROR
                    return 200, b'{}'

                with loopback(module, respond) as (address, requests, _):
                    original = {'model': 'Qwen4Exp', 'messages': [], 'max_tokens': 40,
                                'thinking_token_budget': 20,
                                'chat_template_kwargs': {'thinking_token_budget': 20}}
                    connection = http.client.HTTPConnection(*address, timeout=TIMEOUT)
                    try:
                        connection.request('POST', CHAT_PATH, body=json.dumps(original))
                        response = connection.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.read(), b'{}')
                    finally:
                        connection.close()
                    self.assertEqual([path for path, _ in requests],
                                     [CHAT_PATH, '/tokenize', CHAT_PATH])
                    retry = requests[-1][1]
                    self.assertEqual(retry['max_tokens'], 19)
                    self.assertEqual(retry['thinking_token_budget'], 9)
                    self.assertEqual(retry['chat_template_kwargs']['thinking_token_budget'], 9)

    def test_caller_disconnect_during_tokenize_skips_completion_retry(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                tokenize_started = threading.Event()
                caller_gone = threading.Event()

                def respond(path):
                    if path == '/tokenize':
                        tokenize_started.set()
                        self.assertTrue(caller_gone.wait(TIMEOUT), 'watcher missed caller FIN')
                        return 200, b'{"count":81}'
                    return 400, CONTEXT_ERROR

                with TemporaryDirectory() as captures:
                    with loopback(module, respond, caller_gone=caller_gone,
                                  capture_dir=captures) as (address, requests, log):
                        with socket.create_connection(address, timeout=TIMEOUT) as caller:
                            body = b'{"messages":[],"max_tokens":40}'
                            caller.sendall((
                                f'POST {CHAT_PATH} HTTP/1.1\r\nHost: loopback\r\n'
                                f'Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n'
                            ).encode() + body)
                            self.assertTrue(tokenize_started.wait(TIMEOUT), 'upstream missed tokenize')
                            caller.shutdown(socket.SHUT_WR)
                            self.assertEqual(caller.recv(1), b'')
                        self.assertEqual([path for path, _ in requests], [CHAT_PATH, '/tokenize'])
                        records = [json.loads(line) for line in log.getvalue().splitlines()]
                        self.assertEqual([r['status'] for r in records if r['event'] == 'end'], [499])
                        self.assertTrue(module.flush_captures(TIMEOUT))
                        meta_path, = Path(captures).rglob('*.meta.json')
                        meta = json.loads(meta_path.read_text(encoding='utf-8'))
                        self.assertEqual(meta['status'], 499)
                        self.assertIs(meta['caller_gone'], True)

    def test_malformed_and_non_object_json_are_relayed_verbatim(self):
        for module in SHIMS:
            for body in (b'{"broken"', b'\xff', b' [1, "upstream"] \n', b' null '):
                with self.subTest(shim=module.__name__, body=body):
                    with loopback(module, lambda path: (200, body)) as (address, _, _):
                        connection = http.client.HTTPConnection(*address, timeout=TIMEOUT)
                        try:
                            connection.request('POST', CHAT_PATH, body=b'{"messages":[]}')
                            response = connection.getresponse()
                            self.assertEqual(response.status, 200)
                            self.assertEqual(response.getheader('Content-Length'), str(len(body)))
                            self.assertEqual(response.read(), body)
                        finally:
                            connection.close()

    def test_top_level_thinking_off_overrides_nested_on_and_strips_conflicts(self):
        for module in SHIMS:
            for nested_enabled in (False, True):
                with self.subTest(shim=module.__name__, nested_enabled=nested_enabled):
                    body = json.dumps({
                        'model': 'Qwen4Exp',
                        'enable_thinking': False,
                        'reasoning_effort': 'high',
                        'thinking_token_budget': 50,
                        'chat_template_kwargs': {
                            'enable_thinking': nested_enabled,
                            'reasoning_effort': 'low',
                            'thinking_token_budget': 25,
                            'other_option': 'preserved',
                        },
                    }).encode()
                    rewritten, parsed = module.sanitize_thinking_conflict(body)
                    expected = {
                        'model': 'Qwen4Exp',
                        'chat_template_kwargs': {
                            'enable_thinking': False, 'other_option': 'preserved',
                        },
                    }
                    self.assertEqual(json.loads(rewritten), expected)
                    self.assertEqual(parsed, expected)

    def test_idle_keep_alive_closes_after_first_response(self):
        for module in SHIMS:
            with self.subTest(shim=module.__name__):
                with loopback(module, lambda path: (200, b'{}'), read_timeout=0.25) as (address, _, _):
                    with socket.create_connection(address, timeout=TIMEOUT) as caller:
                        caller.sendall((
                            f'POST {CHAT_PATH} HTTP/1.1\r\nHost: loopback\r\n'
                            'Content-Type: application/json\r\nContent-Length: 15\r\n\r\n'
                            '{"messages":[]}'
                        ).encode())
                        response = http.client.HTTPResponse(caller)
                        try:
                            response.begin()
                            self.assertEqual(response.status, 200)
                            self.assertFalse(response.will_close)
                            self.assertEqual(response.read(), b'{}')
                        finally:
                            response.close()
                        self.assertEqual(caller.recv(1), b'')


class RemoteAuthTests(unittest.TestCase):
    def test_environment_key_is_trimmed_and_unset_env_allows_import(self):
        with patch.dict(os.environ, {}, clear=True):
            loaded = runpy.run_path(remote.__file__)
            self.assertEqual((loaded['UPSTREAM_KEY'], loaded['UPSTREAM_AUTH']), ('', {}))
        with patch.dict(os.environ, {'SHIM_UPSTREAM_KEY': '  env-key\n'}, clear=True):
            self.assertEqual(remote._load_upstream_auth(), (
                'env-key', {'Authorization': 'Bearer env-key'},
            ))

    def test_key_file_has_precedence_at_import(self):
        with TemporaryDirectory() as directory:
            key_file = Path(directory, 'upstream.key')
            key_file.write_text('  file-key\n', encoding='utf-8')
            env = {'SHIM_UPSTREAM_KEY_FILE': f' {key_file} ', 'SHIM_UPSTREAM_KEY': 'env-key'}
            with patch.dict(os.environ, env, clear=True):
                loaded = runpy.run_path(remote.__file__)
            self.assertEqual((loaded['UPSTREAM_KEY'], loaded['UPSTREAM_AUTH']), (
                'file-key', {'Authorization': 'Bearer file-key'},
            ))

    def test_main_loads_key_file_when_auth_is_empty(self):
        with TemporaryDirectory() as directory:
            key_file = Path(directory, 'upstream.key')
            key_file.write_text('startup-key\n', encoding='utf-8')
            env = {'SHIM_UPSTREAM_KEY_FILE': str(key_file)}
            original_open = open

            def open_in_directory(path, *args, **kwargs):
                return original_open(Path(directory, path), *args, **kwargs)

            output = io.StringIO()
            with patch.dict(os.environ, env, clear=True), \
                    patch.multiple(remote, UPSTREAM_KEY='', UPSTREAM_AUTH={}, LISTEN=None,
                                   TARGET=None, TARGET_HOST='127.0.0.1', REQUEST_LOG=None), \
                    patch.object(remote.sys, 'argv', ['shim', '19401', '19402']), \
                    patch.object(remote, 'open', side_effect=open_in_directory, create=True), \
                    patch.object(remote, 'raise_nofile_limit'), \
                    patch.object(remote, 'ShimServer') as server, redirect_stdout(output):
                remote.main()
                server.return_value.__enter__.return_value.serve_forever.assert_called_once_with()
                self.assertEqual(remote.UPSTREAM_AUTH, {'Authorization': 'Bearer startup-key'})
            self.assertIn('key=yes', output.getvalue())
            self.assertNotIn('startup-key', output.getvalue())

    def test_missing_blank_or_invalid_configured_key_file_raises_even_with_fallback(self):
        with TemporaryDirectory() as directory:
            key_file = Path(directory, 'upstream.key')
            env = {'SHIM_UPSTREAM_KEY_FILE': str(key_file), 'SHIM_UPSTREAM_KEY': 'env-key'}
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(RuntimeError):
                    remote._load_upstream_auth()
                for contents in (b' \n\t', b'\xff'):
                    key_file.write_bytes(contents)
                    with self.assertRaises(RuntimeError):
                        remote._load_upstream_auth()


if __name__ == '__main__':
    unittest.main()
