"""Loopback-only transport tests. No service credentials or live endpoints."""
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
import io
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from .. import server
from ..config import Config, Over1MRescueError

_BASE = "http://127.0.0.1:18043/v1"


class CanaryTransportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve() / "empty"
        self.path.touch(mode=0o600)

    def test_credential_destination_and_permissions(self):
        with patch.object(server.http.client, "HTTPConnection") as client:
            for base in ("http://example.invalid:18043/v1", "http://127.0.0.1:18049/v1", _BASE + "/other"):
                with self.assertRaises(Over1MRescueError):
                    server.upstream(base, 2, [], _api_key_file=self.path)
            for mode in (0o644, 0o660, 0o400, 0o700):
                self.path.chmod(mode)
                with self.assertRaises(Over1MRescueError):
                    server.upstream(_BASE, 2, [], _api_key_file=self.path)
            self.path.chmod(0o600)
            link = self.path.with_name("link")
            link.symlink_to(self.path)
            with patch.object(server.os, "fdopen", return_value=io.BytesIO(b"x")) as read:
                for path in (link, self.path.parent):
                    with self.assertRaises(Over1MRescueError):
                        server.upstream(_BASE, 2, [], _api_key_file=path)
                with patch.object(server.os, "geteuid", return_value=os.geteuid() + 1):
                    with self.assertRaises(Over1MRescueError):
                        server.upstream(_BASE, 2, [], _api_key_file=self.path)
                read.assert_not_called()
            for raw in (b"", b"x\r\ny", b"{}", b'{"api_keys":[]}', b"x" * 4097):
                with patch.object(server.os, "fdopen", return_value=io.BytesIO(raw)):
                    with self.assertRaises(Over1MRescueError):
                        server.upstream(_BASE, 2, [], _api_key_file=self.path)
            client.assert_not_called()

    def test_transport_headers_excluded_from_payload(self):
        sentinel = secrets.token_hex(20)
        with patch.object(server.http.client, "HTTPConnection") as client:
            conn = client.return_value
            conn.getresponse.return_value = Mock(status=200, read=Mock(return_value=b"{}"))
            for raw in (sentinel, json.dumps({"api_keys": [sentinel]})):
                with patch.object(server.os, "fdopen", return_value=io.BytesIO(raw.encode())):
                    server.upstream(_BASE, 2, [], _api_key_file=self.path, model="test")
                _, path, body, headers = conn.request.call_args.args
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(headers["X-Fusion-Over1M-No-Rescue"], "1")
                self.assertTrue(headers["Authorization"] == "Bearer " + sentinel)
                self.assertEqual(json.loads(body), {"model": "test", "messages": [], "stream": False})
            server.upstream(_BASE, 2, [])
            self.assertNotIn("Authorization", conn.request.call_args.args[-1])
            self.assertEqual(conn.request.call_args.args[-1]["X-Fusion-Over1M-No-Rescue"], "1")

    def test_late_rejection_has_no_credential_or_success_terminator(self):
        cfg = Config.from_env({"OVER1M_UPSTREAM_BASE_URL": _BASE, "OVER1M_UPSTREAM_API_KEY_FILE": str(self.path),
                               "OVER1M_ENABLE_PLUGINS": "0", "OVER1M_KEEPALIVE_SECONDS": ".01"})
        service = server.Sidecar(cfg, port=0)
        self.addCleanup(service.server_close)
        self.addCleanup(service.shutdown)
        threading.Thread(target=service.serve_forever, args=(.01,), daemon=True).start()
        sentinel = secrets.token_hex(20)
        rejected = Mock(status=401, read=Mock(return_value=sentinel.encode()))

        def delayed_rejection():
            time.sleep(.08)
            return rejected

        log = io.StringIO()
        with (patch.object(server.http.client, "HTTPConnection") as client,
              patch.object(server.os, "fdopen", return_value=io.BytesIO(sentinel.encode())),
              redirect_stdout(log), redirect_stderr(log)):
            conn = client.return_value
            conn.getresponse.side_effect = delayed_rejection
            request = HTTPConnection("127.0.0.1", service.server_port, timeout=3)
            try:
                payload = dict(model="test", messages=[dict(role="user", content="hi")], stream=True)
                request.request("POST", "/v1/chat/completions", json.dumps(payload))
                response = request.getresponse()
                data = response.read().decode()
            finally:
                request.close()
        self.assertEqual(response.status, 400)
        self.assertTrue(conn.request.call_args.args[-1]["Authorization"] == "Bearer " + sentinel)
        self.assertTrue(sentinel not in log.getvalue() + data + str(response.headers))
        rejected.read.assert_called_once_with(65536)
        rejected.close.assert_called_once_with()
        self.assertNotIn(": keepalive", data)
        self.assertIn("error", json.loads(data))
        self.assertNotIn("[DONE]", data)


if __name__ == "__main__":
    unittest.main()
