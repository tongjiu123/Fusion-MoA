"""Offline regressions for over-1M rescue isolation and failure recovery."""
import base64
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "over1m_sidecar.tests"

from ..config import Config, Over1MRescueError
from ..server import Sidecar, _error_code, current_tier, upstream
from .. import strategy_router
from ..tier2_moa_rlm import parallel_map
from ..validation import parse_json, validate_contract, validate_final
from .test_universal_engine import reply, request
from ..universal_common import intermediate
from ..universal_mapreduce import UniversalMapReduceExecutor
from ..virtual_context import VirtualContext
from ..universal_prepass import _data_image, universal_prepass


class ImageValidationTests(unittest.TestCase):
    @staticmethod
    def process(content, cap=32):
        messages, stats = universal_prepass([{"role": "user", "content": content}], image_cap=cap)
        return messages[0]["content"], stats

    def test_all_signatures_normalization_and_minimum_size(self):
        for mime, signature in (("png", b"\x89PNG\r\n\x1a\n"), ("jpeg", b"\xff\xd8\xff"),
                                ("jpg", b"\xff\xd8\xff"), ("gif", b"GIF87a"), ("gif", b"GIF89a"),
                                ("bmp", b"BM"), ("webp", b"RIFF1234WEBP")):
            with self.subTest(mime=mime):
                data = base64.b64encode(signature.ljust(16, b"\0")).decode()
                wrapped = data[:5] + "\r\n" + data[5:]
                source = dict(type="base64", media_type="IMAGE/" + mime.upper(), data=wrapped)
                image = dict(type="image", source=source)
                expected = dict(type="image_url", image_url=dict(url=f"data:image/{mime};base64,{data}"))
                normalized, stats = self.process([image])
                self.assertEqual(normalized, [expected])
                self.assertEqual(source["data"], wrapped)
                self.assertEqual((stats["images"], stats["invalid_images"]), (1, 0))
                uri = f"data:image/{mime};base64,{wrapped}"
                for text in (uri, json.dumps(image), json.dumps(expected)):
                    self.assertEqual(self.process(text)[0], [expected])

    def test_size_boundary(self):
        for size in (15, 20 * 1024 * 1024, 20 * 1024 * 1024 + 1):
            with self.subTest(size=size):
                data = base64.b64encode(b"BM" + bytes(size - 2)).decode()
                _, reason = _data_image("image/bmp", data)
                self.assertEqual(reason, None if size == 20 * 1024 * 1024 else "size")

    def test_invalid_native_blocks_are_redacted_without_consuming_cap(self):
        bad = [{"type": "image"}, {"type": "image", "source": None},
               {"type": "image", "source": {"type": "url", "url": "file:///bad"}},
               {"type": "image_url"}, {"type": "image_url", "image_url": {"url": 12}},
               {"type": "image_url", "image_url": "https://"}]
        good = base64.b64encode(b"BM" + bytes(14)).decode()
        for uri in ("data:image/png;base64,%%", "data:image/png;base64,YQ==",
                    "data:image/png;base64," + good, "data:image/svg+xml;base64," + good,
                    "data:image/bmp;base64," + good[:4] + " " + good[4:],
                    "data:image/webp;base64," + base64.b64encode(b"RIFF" + bytes(12)).decode()):
            bad.append(dict(type="image_url", image_url=dict(url=uri)))
        urls = [dict(type="image_url", image_url=dict(url=f"{scheme}://example.org/file", detail="low"))
                for scheme in ("http", "https")]
        blocks, stats = self.process(urls + bad, cap=2)
        self.assertEqual(blocks[:2], urls)
        self.assertEqual((stats["invalid_images"], stats["images"], stats["omitted_images"]),
                         (len(bad), 2, 0))
        self.assertEqual(blocks[2:], self.process(bad)[0])
        for part in blocks[2:]:
            self.assertEqual(part["type"], "text")
            self.assertRegex(part["text"], r"^\[INVALID_IMAGE_OMITTED sha256=[a-f0-9]{16} reason=[a-z0-9_]+\]$")

    def test_invalid_embedded_data_stays_text(self):
        data = base64.b64encode(b"BM" + bytes(14)).decode()
        for uri in ("data:image/bmp;base64," + data + "!", "data:image/bmp;base64,AA==",
                    "data:image/svg+xml;base64," + data, "data:image/png;base64," + data):
            text = uri + " " + json.dumps(dict(type="image_url", image_url=dict(url=uri)))
            content, stats = self.process(text)
            self.assertEqual(content, text)
            self.assertEqual(stats["extracted_images"], 0)

    def test_sidecar_reaches_upstream_with_redacted_images(self):
        llm = Mock(return_value={"choices": [{"message": {"role": "assistant", "content": "ok"}}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 1}})
        server = Sidecar(Config(enable_specialized_plugins=False), llm, port=0)
        self.addCleanup(server.server_close)
        for anthropic, block in ((True, {"type": "image", "source": {}}),
                                 (False, {"type": "image_url"}),
                                 (False, {"type": "image_url", "image_url": {"url": "data:image/png;base64,!!"}})):
            body = {"model": "test", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"}, block]}]}
            server.run(json.dumps(body), anthropic, "auto", 1_100_000, time.monotonic() + 5, Mock())
            parts = llm.call_args.args[0][0]["content"]
            self.assertEqual(parts[0]["text"], "describe")
            self.assertTrue(parts[1]["text"].startswith("[INVALID_IMAGE_OMITTED "))


class MapLengthTests(unittest.TestCase):
    @staticmethod
    def truncated(text):
        result = reply(text)
        result["choices"][0]["finish_reason"] = "length"
        return result

    def test_retry_only_affected_map_and_charge_every_attempt(self):
        body = request("X" * 5000)
        ctx = VirtualContext(body["messages"])
        attempts = []

        def call(messages, **options):
            text = messages[-1]["content"]
            if text.startswith("[WORKSPACE_EVIDENCE]"):
                self.assertIn("compact evidence", text)
                self.assertIn("sibling evidence", text)
                self.assertNotIn("unfinished", text)
                return reply("done")
            prompt = messages[-2]["content"]
            attempts.append((text, prompt, options["max_tokens"]))
            if "Previous extraction" in prompt:
                return reply("compact evidence")
            if " range=0.." in text:
                return self.truncated("unfinished")
            return reply("sibling evidence")

        executor = UniversalMapReduceExecutor(call, shard_tokens=500, overlap_tokens=0)
        count = len(executor.build_shards(ctx, body, time.monotonic() + 10))
        self.assertGreater(count, 1)
        result = executor.run(ctx, body)
        self.assertEqual(len(attempts), count + 1)
        self.assertEqual(len(set(text for text, _, _ in attempts)), count)
        self.assertTrue(all(cap == 8192 for _, _, cap in attempts))
        retries = [(text, prompt) for text, prompt, _ in attempts if "Previous extraction" in prompt]
        self.assertEqual(len(retries), 1)
        self.assertIn(" range=0..", retries[0][0])
        self.assertIn("<= 1200 words, no raw dumps", retries[0][1])
        self.assertIn("cited bullets", attempts[0][1])
        self.assertIn("Never paste long raw verbatim blocks", attempts[0][1])
        self.assertEqual(result["usage"]["total_tokens"], 32 * (count + 2))
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 7 * (count + 2))

    def test_second_length_keeps_only_visible_text_and_clamps_output(self):
        body = request("source")
        call = Mock(side_effect=[self.truncated("discard"),
                                 self.truncated("<think>hidden</think>cited fact<think>private")])
        executor = UniversalMapReduceExecutor(call, target_max_tokens=8000)
        evidence, usages = executor.gather(VirtualContext(body["messages"]), body, time.monotonic() + 5)
        self.assertIn("[PARTIAL_EXTRACTION_TRUNCATED]\ncited fact", evidence)
        for private in ("discard", "hidden", "private"):
            self.assertNotIn(private, evidence)
        self.assertEqual([c.kwargs["max_tokens"] for c in call.call_args_list], [5200, 5200])
        self.assertEqual([u["total_tokens"] for u in usages], [64])

    def test_reduce_retry_keeps_visible_evidence_and_billing(self):
        body = request("X" * 5500)
        ctx = VirtualContext(body["messages"])
        attempts = []

        def call(messages, **options):
            prompt = messages[-2]["content"]
            attempts.append((prompt, options["max_tokens"]))
            if prompt.startswith("Reduce"):
                return self.truncated("unfinished digest")
            if prompt.startswith("Previous extraction"):
                return self.truncated("verified digest")
            return reply("文" * 2800)

        executor = UniversalMapReduceExecutor(call, target_max_tokens=14000,
                                              shard_tokens=500, overlap_tokens=0)
        evidence, usages = executor.gather(ctx, body, time.monotonic() + 5)
        self.assertIn("[PARTIAL_EXTRACTION_TRUNCATED]\nverified digest", evidence)
        self.assertNotIn("unfinished digest", evidence)
        reduce_count = sum(p.startswith("Reduce") for p, _ in attempts)
        self.assertGreater(reduce_count, 0)
        self.assertEqual([cap for p, cap in attempts if p.startswith("Previous extraction")],
                         [8192] * reduce_count)
        self.assertEqual(sum(u.get("total_tokens", 32) for u in usages), 32 * len(attempts))

    def test_no_visible_output_invalid_billing_and_default_strict_mode(self):
        for text in (None, "   ", "<think>private", "<think>private</think>", "unsafe</think>"):
            with self.subTest(text=text), self.assertRaisesRegex(
                    Over1MRescueError, "Map worker truncated with empty output"):
                intermediate(Mock(return_value=self.truncated(text)), [], {}, time.monotonic() + 5,
                             850000, on_length="salvage")
        bad = self.truncated("fragment")
        bad["usage"]["prompt_tokens"] = -1
        with self.assertRaisesRegex(Over1MRescueError, "Missing upstream answer or usage"):
            intermediate(Mock(return_value=bad), [], {}, time.monotonic() + 5, 850000, on_length="retry")
        with self.assertRaisesRegex(Over1MRescueError, "Truncated upstream answer"):
            intermediate(Mock(return_value=self.truncated("fragment")), [], {}, time.monotonic() + 5, 850000)

    def test_retry_deadline_prevents_second_dispatch(self):
        body = request("source")
        now = [1]

        def call(messages, **options):
            now[0] = 10
            return self.truncated("fragment")

        model = Mock(side_effect=call)
        executor = UniversalMapReduceExecutor(model)
        with patch.object(time, "monotonic", side_effect=lambda: now[0]), \
                self.assertRaises(Over1MRescueError):
            executor.gather(VirtualContext(body["messages"]), body, 5)
        model.assert_called_once()


class FallbackTests(unittest.TestCase):
    def test_real_stall_bills_all_turns_once_and_updates_header(self):
        body = request("abc", "Find x")
        plan = ("universal_rlm", VirtualContext(body["messages"]), {"omitted_images": 0})
        llm = Mock(side_effect=[reply(tool="get_outline") for _ in range(3)] +
                   [reply("source"), reply("answer")])
        with Sidecar(Config(universal_mode=True), llm, 0) as app, \
                patch.object(strategy_router, "plan_universal", return_value=plan):
            sent = Mock()
            result = app.run(json.dumps(body), False, "auto", 1100000, time.monotonic()+180, sent)
        self.assertEqual(llm.call_count, 5)
        self.assertEqual(result["usage"]["prompt_tokens"], 150)
        self.assertEqual(result["usage"]["completion_tokens"], 10)
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 35)
        self.assertEqual(sent.call_args.args[0][2]["Strategy"], "universal-rlm-fallback-mr")

    def test_fallback_gates_and_fanout(self):
        for mode, tier, size, left, reason, allowed in (
                ("auto", "green", 1650000, 90, "No workspace progress for two turns.", True),
                ("auto", "green", 1650001, 100, "No workspace progress for two turns.", False),
                ("auto", "green", 1, 89, "No workspace progress for two turns.", False),
                ("auto", "yellow", 1, 100, "No workspace progress for two turns.", False),
                ("rlm", "green", 1, 100, "No workspace progress for two turns.", False),
                ("auto", "green", 1, 100, "No workspace calculation succeeded", False)):
            ctx = Mock(segments=[Mock(token_est=size)])
            error = Over1MRescueError(reason)
            error.usages = []
            args = (("universal_rlm", ctx, {}), {}, Config(max_fanout=4), Mock(), left + 1)
            with patch.object(time, "monotonic", return_value=1), \
                    patch.object(strategy_router, "UniversalRLMExecutor") as rlm, \
                    patch.object(strategy_router, "UniversalMapReduceExecutor") as mr:
                rlm.return_value.run.side_effect = error
                mr.return_value.run.return_value = reply("done")
                if allowed:
                    _, strategy = strategy_router.execute_plan(*args, mode=mode, tier=tier)
                    self.assertEqual(strategy, "universal_rlm_fallback_mr")
                    mr.return_value.run.assert_called_once_with(ctx, {}, left + 1)
                else:
                    with self.assertRaises(Over1MRescueError):
                        strategy_router.execute_plan(*args, mode=mode, tier=tier)
                    mr.assert_not_called()
                self.assertEqual(rlm.call_args.args[1], 2 if tier == "yellow" else 4)


class TransportTierTests(unittest.TestCase):
    def test_http_to_worker_context_isolation_and_fanout(self):
        import http.client
        import threading
        observed = []
        def model(*args, **kwargs):
            observed.append(current_tier.get())
            return reply("done")
        with Sidecar(Config(universal_mode=True, max_fanout=4), model, 0) as app:
            thread = threading.Thread(target=app.serve_forever, daemon=True)
            thread.start()
            try:
                for value, expected in ((" Yellow ", "yellow"), ("red", "green"), (None, "green")):
                    headers = {"X-Fusion-Over1M-Mode": "mapreduce"}
                    if value:
                        headers["X-Fusion-Over1M-Tier"] = value
                    conn = http.client.HTTPConnection(*app.server_address, timeout=5)
                    try:
                        conn.request("POST", "/v1/chat/completions", json.dumps(request("abc")), headers)
                        with conn.getresponse() as resp:
                            resp.read()
                            self.assertEqual(resp.status, 200)
                            self.assertEqual(resp.getheader("X-Fusion-Over1M-Workers"),
                                             "2" if expected == "yellow" else "4")
                        self.assertEqual(observed, [expected, expected])
                        observed.clear()
                    finally:
                        conn.close()
            finally:
                app.shutdown()
                thread.join()
            self.assertEqual(app.config.max_fanout, 4)

    def test_429_and_headers_inside_parallel_map(self):
        with patch("http.client.HTTPConnection") as client:
            conn = client.return_value
            conn.getresponse.return_value.status = 429
            token = current_tier.set("yellow")
            try:
                with self.assertRaises(Over1MRescueError) as caught:
                    parallel_map(lambda job: upstream("http://localhost", 2, job), [[]], 2, time.monotonic()+5)
            finally:
                current_tier.reset(token)
            self.assertEqual(_error_code(caught.exception), "upstream_busy_shed")
            headers = conn.request.call_args.args[3]
            self.assertEqual(headers["X-Fusion-Over1M-Tier"], "yellow")
            self.assertEqual(headers["X-Fusion-Traffic-Class"], "over1m-bg")
            self.assertEqual(headers["X-Fusion-Over1M-No-Rescue"], "1")
            conn.close.assert_called_once()


class SafeErrors(unittest.TestCase):
    def test_all_static_errors_map_to_safe_codes(self):
        import ast
        for module in ("validation", "universal_common", "universal_mapreduce", "universal_rlm",
                       "strategy_router", "tier2_moa_rlm", "server"):
            tree = ast.parse((Path(__file__).resolve().parents[1] / (module + ".py")).read_text())
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                    continue
                index = {"Over1MRescueError": 0, "_require": 1}.get(node.func.id)
                if index is not None and len(node.args) > index and isinstance(node.args[index], ast.Constant):
                    code = _error_code(Over1MRescueError(node.args[index].value))
                    self.assertRegex(code, r"^[a-z0-9_]+$")
                    self.assertNotEqual(code, "rescue_error", (module, node.lineno))
        self.assertEqual(_error_code(Over1MRescueError("unknown private input")), "rescue_error")
        for value, expected in (('{"x":1,"x":2}', "duplicate_json_member"), ("{", "invalid_upstream_json")):
            with self.assertRaises(Over1MRescueError) as caught:
                parse_json(value)
            self.assertEqual(_error_code(caught.exception), expected)

    def test_bounded_schema_constraints(self):
        schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "object",
                  "properties": {"n": {"exclusiveMinimum": 0}, "s": {"minLength": 2},
                                 "id": {"pattern": "^A[0-9]{3}$"}}}
        body = {"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}
        validate_final({"content": '{"n":1,"s":"ok","id":"A123"}'}, body, "stop")
        for text in ('{"n":0}', '{"s":"a"}', '{"id":"A1234"}'):
            with self.assertRaises(Over1MRescueError):
                validate_final({"content": text}, body, "stop")
        for bad in ({"pattern": "(a+)+"}, {"exclusiveMinimum": True}, {"minLength": -1}, {"$schema": "any"}):
            schema["properties"]["bad"] = bad
            with self.assertRaises(Over1MRescueError):
                validate_contract(body)
