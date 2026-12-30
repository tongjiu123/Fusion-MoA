"""Regressions for the gateway audit, runnable with the standard library."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, PropertyMock, call, patch

from v0948_next import capture, multimodal
from v0948_next.request_controls import normalize_request_body, request_uses_thinking
from v0948_next.response_normalizer import ThinkingStreamNormalizer
from v0948_next.tests.test_bridge_controls import load as load_bridge


class ThinkingPolicyTests(unittest.TestCase):
    def test_opt_outs_forward_the_first_content_chunk_immediately(self):
        bodies = [{"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": True}}]
        for effort in ("none", " OFF ", "FaLsE", "0"):
            bodies.append({"reasoning_effort": effort})
            bodies.append({"reasoning_effort": "high", "chat_template_kwargs": {
                "reasoning_effort": effort, "enable_thinking": True}})
        chunk = {"choices": [{"index": 0, "delta": {"content": "The answer"}, "finish_reason": None}]}
        for body in bodies:
            with self.subTest(body=body):
                self.assertFalse(request_uses_thinking(body))
                normalized = normalize_request_body(body)
                self.assertIs(normalized["chat_template_kwargs"]["enable_thinking"], False)
                normalizer = ThinkingStreamNormalizer(
                    allow_implicit_thinking=request_uses_thinking(normalized))
                self.assertEqual(normalizer.feed(chunk), [chunk])


class CaptureTests(unittest.TestCase):
    def test_shared_media_writers_use_distinct_temporary_files(self):
        replace = os.replace
        ready = threading.Barrier(2, timeout=5)
        paths = []

        def simultaneous_replace(source, destination):
            paths.append(Path(source))
            ready.wait()
            replace(source, destination)

        with tempfile.TemporaryDirectory() as directory, patch.object(capture, "MEDIA", directory), \
             patch.object(capture.os, "getpid", return_value=1), \
             patch.object(capture.os, "replace", side_effect=simultaneous_replace), \
             ThreadPoolExecutor(max_workers=2) as pool:
            payload = base64.b64encode(b"image").decode()
            first = pool.submit(capture._store_media, "image/png", payload)
            second = pool.submit(capture._store_media, "image/png", payload)
            digest = first.result()
            self.assertEqual(second.result(), digest)
            self.assertEqual(len(set(paths)), 2)
            for path in paths:
                self.assertRegex(path.name, r"\.part-[a-f0-9]{32}$")
            self.assertEqual(list(Path(directory).iterdir()), [Path(directory) / (digest + ".png")])
            self.assertEqual((Path(directory) / (digest + ".png")).read_bytes(), b"image")

    def test_capture_filename_distinguishes_instances_and_analyst_log_keeps_its_name(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(capture, "_day_dir", return_value=directory):
            with patch.dict(os.environ, {"FUSION_PORT": "190-36/"}):
                capture._write_task(("caller_request", "120000", 1, {}, b'{"model":"d12"}'))
            for tag in ("ab1234", "cd5678"):
                with patch.dict(os.environ, {"FUSION_PORT": "!"}), patch.object(capture, "_INSTANCE_TAG", tag):
                    capture._write_task(("write", "120000", 1, "caller-response", {"tag": tag}))
                    capture._write_task(("append", "analysts.jsonl", {"tag": tag}))
            folder = Path(directory)
            self.assertEqual(sorted(path.name for path in folder.iterdir()), [
                "120000-19036-00001.caller-request.json", "120000-ab1234-00001.caller-response.json",
                "120000-cd5678-00001.caller-response.json", "analysts.jsonl",
            ])
            self.assertEqual([json.loads(line) for line in (folder / "analysts.jsonl").read_text().splitlines()],
                             [{"tag": "ab1234"}, {"tag": "cd5678"}])


class AnalystCaptureTests(unittest.IsolatedAsyncioTestCase):
    async def test_executor_skips_body_access_while_memo_and_experts_are_archived(self):
        # The transport is mocked. Only the optional httpx import needs a stub on the host.
        httpx_import = (nullcontext() if importlib.util.find_spec("httpx")
                        else patch.dict(sys.modules, {"httpx": ModuleType("httpx")}))
        with httpx_import:
            from v0948_next.gateway_base import ModelEndpoint, capture_analyst_exchange
            from v0948_next.gateway_integration import GenericMOAOrchestrator
            from v0948_next.proposal_review import MEMO_INSTRUCTION

            captures = []
            executor_content = PropertyMock(side_effect=AssertionError("Executor body was read"))

            class ExecutorRequest(SimpleNamespace):
                content = executor_content

            async def post(url, *, json, timeout, extensions=None):
                is_memo = json["messages"][-1]["content"].startswith(MEMO_INSTRUCTION)
                if is_memo or json["model"] != "d12":
                    request = SimpleNamespace(url=url, extensions=extensions or {},
                                              content=encode(json).encode())
                else:
                    request = ExecutorRequest(url=url, extensions=extensions or {})
                payload = {"choices": [{"message": {"content": "Review completed"}, "finish_reason": "stop"}]}
                response = SimpleNamespace(request=request, status_code=200, elapsed=timedelta(seconds=0.25),
                                           headers={}, is_stream_consumed=False, aread=AsyncMock(),
                                           json=lambda: payload, raise_for_status=lambda: None)
                await capture_analyst_exchange(response)
                return response

            encode = json.dumps
            messages = [{"role": "user", "content": "Inspect the result"}]
            body = {"messages": messages, "model": "public"}
            actors = ("D16", "D9", "D13")
            analysts = {actor: ModelEndpoint(actor.lower(), f"http://{actor.lower()}/v1") for actor in actors}
            profiles = {"proposal": {"max_tokens": 32}, "reviewers": {
                actor: {"timeout_seconds": 1, "max_tokens": 32} for actor in actors}}
            with tempfile.TemporaryDirectory() as directory, \
                 patch.object(capture, "append", side_effect=lambda *record: captures.append(record)):
                gateway = GenericMOAOrchestrator(
                    executor=ModelEndpoint("d12", "http://d12/v1"), analysts=analysts,
                    run_id="audit", trace_path=Path(directory) / "trace.jsonl",
                    client=SimpleNamespace(post=post), proposal_review_profiles=profiles)
                status, _ = await gateway._call_executor(body, messages, public_model="public")
                self.assertEqual(status, 200)
                executor_content.assert_not_called()
                self.assertEqual(captures, [])
                await gateway._consult_review(body, messages, messages, public_model="public",
                                             task_id="test", deadline=time.monotonic() + 5)
                await gateway._call_analyst(SimpleNamespace(actor_hint="D16"), {
                    "model": "d16", "messages": messages})

            self.assertCountEqual([record["request"]["model"] for _, record in captures],
                                  ["d12", "d16", "d9", "d13", "d16"])
            for name, record in captures:
                self.assertEqual(name, "analysts.jsonl")
                self.assertEqual(set(record), {"t", "url", "status", "elapsed_seconds", "request", "response"})
                self.assertEqual(record["status"], 200)
                self.assertEqual(record["elapsed_seconds"], 0.25)
                self.assertEqual(record["response"]["choices"][0]["message"]["content"], "Review completed")
            memo = next(record["request"] for _, record in captures if record["request"]["model"] == "d12")
            self.assertTrue(memo["messages"][-1]["content"].startswith(MEMO_INSTRUCTION))
            self.assertEqual(captures[-1][1]["request"], {"model": "d16", "messages": messages})


class MediaBudgetTests(unittest.TestCase):
    @staticmethod
    def attachment(data, mime):
        encoded = base64.b64encode(data).decode()
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}

    def test_pruned_unsupported_attachment_is_never_converted(self):
        older = self.attachment(b"GIF89a old", "image/gif")
        newest = self.attachment(b"\x89PNG\r\n\x1a\nnew", "image/png")
        body = {"messages": [{"role": "user", "content": [older, newest]}]}
        with patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "1"}), \
             patch.dict(multimodal.LIMITS, {"max_attachments": 1}), \
             patch.object(multimodal, "_probe", return_value={"width": 4, "height": 4}) as probe:
            multimodal.validate_media(body)
        probe.assert_called_once_with(b"\x89PNG\r\n\x1a\nnew", "image/png")
        self.assertEqual(list(multimodal.media_parts(body["messages"])), [newest])
        self.assertIn("not attached", body["messages"][0]["content"][0]["text"])

    def test_oversized_unsupported_payload_is_rejected_before_base64_decode(self):
        body = {"messages": [{"role": "user", "content": [self.attachment(b"GIF89a huge", "image/gif")]}]}
        with patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "1"}), \
             patch.dict(multimodal.LIMITS, {"image_max_bytes": 8}), \
             patch.object(multimodal.base64, "b64decode") as decode, \
             patch.object(multimodal, "_probe") as probe, self.assertRaises(multimodal.MediaError) as raised:
            multimodal.validate_media(body)
        self.assertEqual((raised.exception.status, raised.exception.kind), (413, "media_too_large"))
        decode.assert_not_called()
        probe.assert_not_called()

    def test_saturated_video_quota_skips_animation_and_keeps_older_still_image(self):
        still_bytes = b"GIF89a still"
        animated_bytes = b"GIF89a animated"
        video_bytes = b"\x00\x00\x00\x0cftypisom"
        video = {"type": "video_url", "video_url": {
            "url": "data:video/mp4;base64," + base64.b64encode(video_bytes).decode()}}
        parts = [self.attachment(still_bytes, "image/gif"),
                 self.attachment(animated_bytes, "image/gif"), video]
        body = {"messages": [{"role": "user", "content": parts}]}
        png = b"\x89PNG\r\n\x1a\nconverted"

        def fake_probe(data, mime, mode=None):
            if data == animated_bytes:
                self.assertEqual(mode, "convert_still_only")
                return {"skip_animation": True}
            if data == still_bytes:
                self.assertEqual(mode, "convert_still_only")
                return {"mime": "image/png", "data": base64.b64encode(png).decode()}
            return {"width": 4, "height": 4, "duration": 1.0}

        with patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "1"}), \
             patch.dict(multimodal.LIMITS, {"max_attachments": 2, "max_videos": 1}), \
             patch.object(multimodal, "_probe", side_effect=fake_probe) as probe:
            multimodal.validate_media(body)
        self.assertEqual(list(multimodal.media_parts(body["messages"])), [
            self.attachment(png, "image/png"), video,
        ])
        self.assertEqual(probe.call_args_list[:2], [
            call(animated_bytes, "image/gif", mode="convert_still_only"),
            call(still_bytes, "image/gif", mode="convert_still_only"),
        ])


class BridgePolicyTests(unittest.TestCase):
    def test_caller_policy_overrides_bridge_defaults_without_a_task_id(self):
        logger = ModuleType("litellm.integrations.custom_logger")
        logger.CustomLogger = object
        defaults = {"moa": {"mode": "auto"}, "top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": True}}
        outgoing = {"messages": [], "extra_body": defaults,
                    "chat_template_kwargs": {"template_flag": "keep", "reasoning_effort": "medium"}}
        body = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
                "reasoning_effort": "none", "thinking_token_budget": 0, "moa": {"mode": "panel_once"}}
        kwargs = {"litellm_params": {"custom_llm_provider": "openai", "proxy_server_request": {"body": body}},
                  "additional_args": {"complete_input_dict": outgoing}}
        with patch.dict(sys.modules, {logger.__name__: logger}), patch.dict(os.environ, {"FUSION_TERMINAL_COMPAT": "0"}):
            callback = load_bridge("callback").AnthropicHeartbeat()
            callback.log_pre_api_call("model", [], kwargs)
            self.assertEqual(outgoing["reasoning_effort"], "none")
            self.assertEqual(outgoing["extra_body"], {
                "top_k": 20, "thinking_token_budget": 0, "moa": {"mode": "panel_once"},
                "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off", "template_flag": "keep"},
            })
            self.assertNotIn("metadata", outgoing)
            self.assertEqual(defaults["moa"], {"mode": "auto"})

            outgoing["extra_body"] = defaults
            kwargs["litellm_params"]["proxy_server_request"]["body"] = {"thinking_token_budget": True}
            callback.log_pre_api_call("model", [], kwargs)
            self.assertNotIn("thinking_token_budget", outgoing["extra_body"])


if __name__ == "__main__":
    unittest.main()
