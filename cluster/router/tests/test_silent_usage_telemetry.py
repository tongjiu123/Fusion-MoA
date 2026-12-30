from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Queue
import tempfile
import threading
import unittest

from cluster.router import backup_router as router


CALLER_MODEL = "telemetry-test"
FUSION_MODEL = "fusion-test"
USAGE = {
    "prompt_tokens": 147,
    "completion_tokens": 21,
    "total_tokens": 168,
    "prompt_tokens_details": {
        "cached_tokens": 96, "created_cache_tokens": 16, "multimodal_tokens": {"image": 24},
    },
    "completion_tokens_details": {"reasoning_tokens": 11},
}
CONTENT = {
    "id": "chatcmpl-test", "object": "chat.completion.chunk", "model": FUSION_MODEL,
    "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}],
}
FINISH = dict(CONTENT, choices=[
    {"index": 0, "delta": {}, "finish_reason": "length"},
    {"index": 1, "delta": {}, "finish_reason": "stop"},
    {"index": 2, "delta": {}, "finish_reason": None},
])
USAGE_ONLY = dict(CONTENT, choices=[], usage=USAGE)
DONE = b"data: [DONE]\n\n"


def sse(obj, event=None):
    prefix = ("event: %s\n" % event).encode() if event else b""
    return prefix + b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n"


class UpstreamHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.put((self.path, body))
        content_type, response_body = self.server.replies.get(timeout=5)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(response_body)))
        self.end_headers()
        self.wfile.write(response_body)

    def log_message(self, *args):
        pass


class SilentUsageTelemetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.capture_dir = root / "captures"

        self.upstream = self.start_server(UpstreamHandler)
        self.upstream.requests = Queue()
        self.upstream.replies = Queue()
        base_url = "http://127.0.0.1:%d/v1" % self.upstream.server_port
        config_path = root / "router.json"
        config_path.write_text(json.dumps({
            "capture_dir": str(self.capture_dir),
            "thinking_policy_file": str(root / "THINKING-POLICY"),
            "fusion": {
                "openai_base": base_url,
                "anthropic_base": base_url,
                "model": FUSION_MODEL,
                "timeout_seconds": 2,
            },
            "models": {CALLER_MODEL: {"family": "fusion"}},
        }), encoding="utf-8")

        captures = self.capture_info = Queue()

        class CapturingHandler(router.Handler):
            def do_POST(self):
                super().do_POST()
                captures.put(self.capture_info)

        CapturingHandler.config = router.Config(config_path)
        self.server = self.start_server(CapturingHandler)

    def start_server(self, handler):
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01},
                                  daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        return server

    def relay(self, path, request, response, content_type):
        previous_captures = set(self.capture_dir.glob("*/*.meta.json"))
        self.upstream.replies.put((content_type, response))
        connection = HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            connection.request("POST", path, json.dumps(request), {"Content-Type": "application/json"})
            caller_response = connection.getresponse()
            caller_body = caller_response.read()
            self.assertEqual(caller_response.status, 200, caller_body)
        finally:
            connection.close()
        upstream_path, upstream_request = self.upstream.requests.get(timeout=5)
        self.assertEqual(upstream_path, path)
        capture_info = self.capture_info.get(timeout=5)
        self.assertTrue(router.flush_captures())
        added_captures = set(self.capture_dir.glob("*/*.meta.json")) - previous_captures
        self.assertEqual(len(added_captures), 1)
        metadata = json.loads(added_captures.pop().read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], 200)
        self.assertIsNone(metadata["note"])
        for key in ("usage", "finish_reason", "synthetic_usage_stripped"):
            self.assertEqual(metadata.get(key), capture_info.get(key))
        return upstream_request, caller_body, metadata

    def relay_openai_stream(self, response, **options):
        request = {
            "model": CALLER_MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
            **options,
        }
        return self.relay("/v1/chat/completions", request, response, "text/event-stream")

    def test_injects_usage_and_strips_usage_only_event_and_delimiter(self):
        # vLLM may separate the usage event with CRLF before the terminal sentinel.
        no_finish = dict(CONTENT, choices=[{"index": 2, "delta": {}, "finish_reason": None}])
        stream = (sse(CONTENT) + sse(FINISH) + sse(no_finish)
                  + sse(USAGE_ONLY).replace(b"\n", b"\r\n") + DONE)
        upstream, response, metadata = self.relay_openai_stream(stream)
        self.assertEqual(upstream["stream_options"], {"include_usage": True})
        self.assertEqual(response, sse(dict(CONTENT, model=CALLER_MODEL))
                         + sse(dict(FINISH, model=CALLER_MODEL))
                         + sse(dict(no_finish, model=CALLER_MODEL)) + DONE)
        self.assertEqual(metadata["usage"], USAGE)
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertIs(metadata["synthetic_usage_stripped"], True)

    def test_overrides_false_but_preserves_other_stream_options(self):
        stream = sse(CONTENT) + sse(FINISH) + sse(USAGE_ONLY) + DONE
        upstream, response, metadata = self.relay_openai_stream(
            stream, stream_options={"include_usage": False, "continuous_usage_stats": True})
        self.assertEqual(upstream["stream_options"],
                         {"include_usage": True, "continuous_usage_stats": True})
        self.assertEqual(response, sse(dict(CONTENT, model=CALLER_MODEL))
                         + sse(dict(FINISH, model=CALLER_MODEL)) + DONE)
        self.assertEqual(metadata["usage"], USAGE)
        self.assertIs(metadata["synthetic_usage_stripped"], True)

    def test_keeps_explicitly_requested_usage_chunk(self):
        stream = sse(CONTENT) + sse(FINISH) + sse(USAGE_ONLY) + DONE
        upstream, response, metadata = self.relay_openai_stream(
            stream, stream_options={"include_usage": True})
        self.assertEqual(upstream["stream_options"], {"include_usage": True})
        self.assertEqual(response, sse(dict(CONTENT, model=CALLER_MODEL))
                         + sse(dict(FINISH, model=CALLER_MODEL))
                         + sse(dict(USAGE_ONLY, model=CALLER_MODEL)) + DONE)
        self.assertEqual(metadata["usage"], USAGE)
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertNotIn("synthetic_usage_stripped", metadata)

    def test_removes_usage_field_from_chunks_with_choices(self):
        combined = dict(CONTENT, usage=USAGE)
        stream = sse(combined) + sse(dict(FINISH, usage=None)) + DONE
        upstream, response, metadata = self.relay_openai_stream(stream)
        self.assertEqual(upstream["stream_options"], {"include_usage": True})
        self.assertEqual(response, sse(dict(CONTENT, model=CALLER_MODEL))
                         + sse(dict(FINISH, model=CALLER_MODEL)) + DONE)
        self.assertEqual(metadata["usage"], USAGE)
        self.assertEqual(metadata["finish_reason"], "stop")
        self.assertNotIn("synthetic_usage_stripped", metadata)

    def test_nonstreaming_responses_record_usage_and_finish_reason(self):
        openai_response = {
            "model": FUSION_MODEL,
            "choices": [{"index": 0, "message": {"content": "hello"}, "finish_reason": "stop"}],
            "usage": USAGE,
        }
        anthropic_response = {
            "type": "message", "model": FUSION_MODEL, "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn", "usage": {"input_tokens": 147, "output_tokens": 21},
        }
        for path, obj, finish_reason in (
                ("/v1/chat/completions", openai_response, "stop"),
                ("/v1/messages", anthropic_response, "end_turn")):
            with self.subTest(path=path):
                request = {"model": CALLER_MODEL, "stream": False,
                           "messages": [{"role": "user", "content": "hello"}]}
                upstream, response, metadata = self.relay(
                    path, request, json.dumps(obj).encode(), "application/json")
                self.assertNotIn("stream_options", upstream)
                self.assertEqual(json.loads(response), dict(obj, model=CALLER_MODEL))
                self.assertEqual(metadata["usage"], obj["usage"])
                self.assertEqual(metadata["finish_reason"], finish_reason)
                self.assertNotIn("synthetic_usage_stripped", metadata)

    def test_streaming_anthropic_usage_is_merged_without_injecting_options(self):
        input_usage = {
            "input_tokens": 147, "output_tokens": 1,
            "cache_creation_input_tokens": 16, "cache_read_input_tokens": 96,
        }
        start = {"type": "message_start", "message": {"model": FUSION_MODEL, "usage": input_usage}}
        content = {"type": "content_block_delta", "index": 0,
                   "delta": {"type": "text_delta", "text": "hello"}}
        delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                 "usage": {"output_tokens": 21}}
        stop = {"type": "message_stop"}
        tail = b"".join(sse(obj, obj["type"]) for obj in (content, delta, stop))
        stream = sse(start, "message_start") + tail
        request = {"model": CALLER_MODEL, "stream": True, "max_tokens": 100,
                   "messages": [{"role": "user", "content": "hello"}]}
        upstream, response, metadata = self.relay("/v1/messages", request, stream, "text/event-stream")
        self.assertNotIn("stream_options", upstream)
        expected_start = dict(start, message=dict(start["message"], model=CALLER_MODEL))
        self.assertEqual(response, sse(expected_start, "message_start") + tail)
        self.assertEqual(metadata["usage"], dict(input_usage, output_tokens=21))
        self.assertEqual(metadata["finish_reason"], "end_turn")
        self.assertNotIn("synthetic_usage_stripped", metadata)


class UsageOnlyChunkTests(unittest.TestCase):
    def test_error_markers_protect_chunks_from_being_discarded(self):
        for error_marker in ({"error": {"message": "failure"}}, {"object": "error"}):
            with self.subTest(error_marker=error_marker):
                self.assertFalse(router._is_usage_only_openai_chunk(dict(USAGE_ONLY, **error_marker)))

    def test_accepts_empty_null_and_missing_choices(self):
        for obj in (USAGE_ONLY, dict(USAGE_ONLY, choices=None), {"usage": USAGE}):
            with self.subTest(obj=obj):
                self.assertTrue(router._is_usage_only_openai_chunk(obj))


if __name__ == "__main__":
    unittest.main()
