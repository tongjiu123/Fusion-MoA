import asyncio
import base64
from copy import deepcopy
import io
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import httpx
except ModuleNotFoundError as exc:
    if exc.name != "httpx":
        raise
    httpx = None
try:
    from PIL import Image
except ModuleNotFoundError as exc:
    if exc.name != "PIL":
        raise
    Image = None

from v0948_next.evidence_base import _message_projection, _message_ref
from v0948_next.context_compact import RollingCompactCheckpointStore
from v0948_next.multimodal import (
    LIMITS, MEDIA_SCOPE, MediaError, _probe, capabilities, has_media, media_parts,
    memo_record_content, project_media, validate_media,
)
from v0948_next.media_probe import sample_indices
from v0948_next.proposal_review import review_packet
from v0948_next.task_identity import stable_task_text

if httpx is not None:
    from v0948_next.gateway_base import GenericMOAOrchestrator as BaseOrchestrator
    from v0948_next.tests import test_proposal_review_runtime as runtime

try:
    from v0948_next.admission import Admission, InferenceAdmissionMiddleware
except ModuleNotFoundError as exc:
    if exc.name not in {"starlette", "anyio"}:
        raise
    Admission = None


def image_bytes(color="red", size=(32, 32), fmt="PNG"):
    if Image is None:
        raise unittest.SkipTest("image fixtures require Pillow")
    output = io.BytesIO()
    Image.new("RGB", size, color).save(output, format=fmt)
    return output.getvalue()


def part(data=None, mime="image/png"):
    data = image_bytes() if data is None else data
    key = "video_url" if mime.startswith("video/") else "image_url"
    return {"type": key, key: {"url": "data:" + mime + ";base64," + base64.b64encode(data).decode()}}


def request(attachment=None):
    return {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is visible?"}, attachment or part()]}]}


class MediaValidationTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "1",
                                          "FUSION_MEDIA_PROBE_PYTHON": sys.executable})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_png_and_jpeg_decode_and_input_is_unchanged(self):
        for mime, fmt in (("image/png", "PNG"), ("image/jpeg", "JPEG")):
            body = request(part(image_bytes(fmt=fmt), mime))
            original = deepcopy(body)
            validate_media(body)
            self.assertEqual(body, original)

    def test_text_request_works_when_disabled_and_decoder_missing(self):
        with patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "0",
                                    "FUSION_MEDIA_PROBE_PYTHON": "/missing"}):
            validate_media({"messages": [{"role": "user", "content": "hello"}]})
            self.assertFalse(capabilities()["enabled"])
            with self.assertRaises(MediaError) as raised:
                validate_media(request(part(b"image")))
            self.assertEqual(raised.exception.kind, "media_disabled")

    def test_history_beyond_the_cap_is_pruned_not_refused(self):
        # The cap is per prompt and the prompt is the whole conversation, so an agent
        # that keeps attaching screenshots used to cross it once and then fail every
        # later turn forever. Over the cap the oldest attachments are dropped instead.
        extra = 5
        total = LIMITS["max_attachments"] + extra
        body = {"messages": []}
        for index in range(total):
            body["messages"].append({"role": "user", "content": [
                {"type": "text", "text": "shot %d" % index}, part(image_bytes())]})
        with patch("v0948_next.multimodal._probe", return_value={"width": 32, "height": 32}):
            validate_media(body)
        kept = list(media_parts(body["messages"]))
        self.assertEqual(len(kept), LIMITS["max_attachments"])
        notes = [p for message in body["messages"] if isinstance(message.get("content"), list)
                 for p in message["content"]
                 if p.get("type") == "text" and "not attached" in p.get("text", "")]
        self.assertEqual(len(notes), extra)
        self.assertIn("sha256:", notes[0]["text"])
        # The kept ones are the newest, and the oldest message keeps its own text part.
        self.assertEqual(body["messages"][-1]["content"][-1]["type"], "image_url")
        self.assertEqual(body["messages"][0]["content"][0]["text"], "shot 0")

    def test_at_the_cap_nothing_is_touched(self):
        body = {"messages": [{"role": "user", "content": [part(image_bytes())]}
                             for _ in range(LIMITS["max_attachments"])]}
        before = deepcopy(body)
        with patch("v0948_next.multimodal._probe", return_value={"width": 32, "height": 32}):
            validate_media(body)
        self.assertEqual(body, before)

    def test_extra_videos_are_pruned_to_the_video_cap(self):
        body = {"messages": [{"role": "user", "content": [
            part(b"video", "video/mp4"), part(b"video", "video/mp4")]}]}
        with patch("v0948_next.multimodal._probe",
                   return_value={"width": 640, "height": 480, "duration": 3.0}):
            validate_media(body)
        kept = list(media_parts(body["messages"]))
        self.assertEqual(len(kept), LIMITS["max_videos"])
        self.assertEqual(kept[0]["type"], "video_url")

    def test_media_is_accepted_in_a_tool_message_and_refused_elsewhere(self):
        # The Claude bridge delivers a Claude Code Read image as a tool message.
        validate_media({"messages": [
            {"role": "user", "content": "read it"},
            {"role": "tool", "tool_call_id": "c1", "content": [part(image_bytes())]}]})
        for role in ("assistant", "system"):
            with self.assertRaisesRegex(MediaError, "user or tool messages"):
                validate_media({"messages": [{"role": role, "content": [part(image_bytes())]}]})

    def test_projection_preserves_non_string_schema_types(self):
        for schema_type in (["string", "null"], {"unexpected": "schema"}, None, 5):
            value = {"properties": {"optional": {"type": schema_type}}}
            self.assertEqual(project_media(value), value)
            self.assertFalse(has_media([{"role": "user", "content": [{"type": schema_type}]}]))

    def test_invalid_format_encoding_remote_url_and_override_reject_before_probe(self):
        cases = []
        for url in ("https://example.com/image.png", "file:///tmp/a.png",
                    "data:image/png;base64,%%%", "data:image/gif;base64,YWJj"):
            attachment = part()
            attachment["image_url"]["url"] = url
            cases.append(request(attachment))
        for field in ("mm_processor_kwargs", "media_io_kwargs", "multi_modal_data"):
            body = request()
            body[field] = {"max_frames": 999}
            cases.append(body)
        body = request()
        body["messages"][0]["content"][1]["max_pixels"] = 9999999
        cases.append(body)
        with patch("v0948_next.multimodal._probe") as probe:
            for body in cases:
                with self.subTest(body_keys=list(body)), self.assertRaises(MediaError):
                    validate_media(body)
            probe.assert_not_called()

    def test_corrupt_media_still_fails_decode(self):
        for attachment in (part(b"not an image"), part(b"not a video", "video/mp4")):
            with self.assertRaises(MediaError):
                validate_media(request(attachment))

    def test_mislabelled_but_valid_image_is_relabelled_not_refused(self):
        # Both PNG and JPEG are supported. Only correct the MIME label.
        for data, declared, corrected in ((image_bytes(), "image/jpeg", "image/png"),
                                          (image_bytes(fmt="JPEG"), "image/png", "image/jpeg")):
            body = request(part(data, declared))
            validate_media(body)
            urls = [p["image_url"]["url"] for p in body["messages"][0]["content"]
                    if p.get("type") == "image_url"]
            self.assertTrue(any(u.startswith("data:%s;base64," % corrected) for u in urls), corrected)
            carried = [base64.b64decode(u.split(",", 1)[1]) for u in urls]
            self.assertIn(data, carried)        # bytes untouched, only the label changed

    def test_formats_the_executor_cannot_take_are_converted_or_named(self):
        # GIF/WebP/BMP are converted before anything counts them: animated ones become an
        # MP4 on the video path, still ones become PNG. Only what cannot be converted at
        # all still errors, and then the reason is carried out rather than swallowed.
        for fmt in ("GIF", "BMP"):
            body = request(part(image_bytes("blue", (16, 16), fmt), "image/png"))
            validate_media(body)
            urls = [p[p["type"]]["url"] for p in media_parts(body["messages"])]
            self.assertTrue(all(u.startswith("data:image/png;base64,") for u in urls), fmt)
        tiff = image_bytes("blue", (16, 16), "TIFF")
        with self.assertRaises(MediaError) as raised:
            validate_media(request(part(tiff, "image/png")))
        self.assertIn("cannot be decoded", str(raised.exception))
        self.assertIn("(", str(raised.exception))      # the reason came through

    def test_actual_dimension_limit_and_byte_limit(self):
        # Decoded size is what counts; the probe receives the same limits as the validator.
        with patch.dict("v0948_next.multimodal.LIMITS", {"image_max_pixels": 1_048_576}):
            with self.assertRaises(MediaError):
                validate_media(request(part(image_bytes(size=(1025, 1024)))))
            validate_media(request(part(image_bytes(size=(1024, 1024)))))
        with patch("v0948_next.multimodal._probe") as probe:
            with self.assertRaises(MediaError) as raised:
                validate_media(request(part(b"x" * (LIMITS["image_max_bytes"] + 1))))
            self.assertEqual(raised.exception.status, 413)
            probe.assert_not_called()

    def test_video_source_frames_are_not_sample_limit(self):
        metadata = {"ok": True, "width": 320, "height": 240,
                    "duration": 5, "source_frames": 150, "sampled_frames": 8}
        with patch("v0948_next.multimodal._probe", return_value=metadata):
            validate_media(request(part(b"bounded video fixture", "video/mp4")))
        for key, value in (("duration", 21), ("width", 1281), ("height", 721),
                           ("duration", float("nan"))):
            with patch("v0948_next.multimodal._probe", return_value={**metadata, key: value}):
                with self.assertRaises(MediaError):
                    validate_media(request(part(b"bounded video fixture", "video/mp4")))

    def test_decoder_timeout_missing_dependency_and_bad_output_fail_closed(self):
        cases = [subprocess.TimeoutExpired("decoder", 10), OSError("not executable")]
        for error in cases:
            with patch("subprocess.run", side_effect=error), self.assertRaises(MediaError) as raised:
                _probe(image_bytes(), "image/png")
            self.assertEqual(raised.exception.kind, "media_unavailable")
        for code, output in ((0, b"not json"), (0, b"{}"), (3, b'{"ok":false}')):
            result = subprocess.CompletedProcess([], code, output, b"")
            with patch("subprocess.run", return_value=result), self.assertRaises(MediaError):
                _probe(image_bytes(), "image/png")

    def test_timed_out_decoder_leaves_no_media_file_or_directory(self):
        real_run = subprocess.run
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "media_probe.py"
            record = Path(directory) / "created-file.txt"
            helper.write_text(
                "import os, pathlib, tempfile, time\n"
                "f = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)\n"
                "f.write(b'private media bytes'); f.close()\n"
                "pathlib.Path(os.environ['PROBE_TEST_RECORD']).write_text(f.name)\n"
                "time.sleep(30)\n"
            )
            def short_timeout(*args, **kwargs):
                self.assertEqual(kwargs["timeout"], 10)
                kwargs["timeout"] = 0.5
                return real_run(*args, **kwargs)
            with patch("v0948_next.multimodal.Path", return_value=helper), \
                    patch("subprocess.run", side_effect=short_timeout), \
                    patch.dict(os.environ, {"PROBE_TEST_RECORD": str(record)}), \
                    self.assertRaises(MediaError) as raised:
                _probe(b"bounded video fixture", "video/mp4")
            self.assertEqual(raised.exception.kind, "media_unavailable")
            created = Path(record.read_text())
            self.assertFalse(created.exists())
            self.assertFalse(created.parent.exists())

    def test_video_probe_sampling_matches_configured_loader_formula(self):
        self.assertEqual(sample_indices(150, 30), [0, 21, 43, 64, 85, 106, 128, 149])
        self.assertEqual(sample_indices(30, 30), [0, 10, 19, 29])
        self.assertEqual(sample_indices(2, 30), [0, 1])

    def test_native_memo_and_bounded_references_preserve_text_and_identity(self):
        media = part(b"distinctive fixture bytes" * 12000)
        messages = request(media)["messages"]
        original = deepcopy(messages)
        memo = memo_record_content(messages, [])
        self.assertEqual(memo[1], media)
        self.assertNotIn(media["image_url"]["url"], memo[0]["text"])
        packet = review_packet(messages, messages, "Observed red object")
        serialized = json.dumps(packet)
        self.assertLess(len(serialized), 2000)
        self.assertIn("not directly seen", serialized)
        self.assertIn("What is visible?", serialized)
        self.assertNotIn("base64", serialized)
        self.assertLess(len(json.dumps(_message_projection(messages[0]))), 1000)
        self.assertEqual(_message_ref(0, messages[0]), _message_ref(0, deepcopy(messages[0])))
        different = request(part(b"different"))["messages"]
        self.assertNotEqual(_message_ref(0, messages[0]), _message_ref(0, different[0]))
        self.assertNotEqual(stable_task_text(messages), stable_task_text(different))
        self.assertEqual(messages, original)
        if httpx is None:
            self.skipTest("executor transport import requires httpx")
        forwarded = BaseOrchestrator._upstream_body({"messages": messages}, model="d12", messages=messages)
        self.assertEqual(forwarded["messages"][-1], messages[0])
        self.assertNotIn("base64", json.dumps(project_media({"trace": json.dumps(messages)})))


@unittest.skipUnless(httpx is not None and Image is not None, "media runtime requires httpx and Pillow")
class MediaRuntimeTests(unittest.IsolatedAsyncioTestCase):
    if httpx is not None:
        asyncSetUp = runtime.ProposalReviewRuntimeTests.asyncSetUp
        body = runtime.ProposalReviewRuntimeTests.body
        run_request = runtime.ProposalReviewRuntimeTests.run_request
        executors = runtime.ProposalReviewRuntimeTests.executors

    async def test_panel_sends_original_media_only_to_d12(self):
        body = self.body()
        attachment = part()
        body["messages"][-1]["content"] = [{"type": "text", "text": "Identify the shape"}, attachment]
        result = await self.run_request(body)
        self.assertEqual(result.status_code, 200)
        memo_body = self.requests[0][1]
        self.assertEqual(memo_body["messages"][-2]["content"][1], attachment)
        self.assertIn("Inspect the attached media", memo_body["messages"][-1]["content"])
        final = self.executors()[0]
        self.assertEqual(memo_body["messages"][:-1], final["messages"][:-1])
        self.assertIn(body["messages"][-1], final["messages"])
        for actor, sent in self.requests:
            if actor != "d12":
                self.assertNotIn("base64", json.dumps(sent))
                self.assertIn("not directly seen", json.dumps(sent))
        self.assertNotIn("base64", (Path(self.tmp.name) / "trace.jsonl").read_text())

    def image_history_body(self, count, task_id="test-task"):
        body = self.body(task_id)
        images = [part(image_bytes(color=(index, 0, 255 - index))) for index in range(count)]
        midpoint = count // 2
        for message, attachments in ((body["messages"][1], images[:midpoint]),
                                     (body["messages"][-1], images[midpoint:])):
            message["content"] = [{"type": "text", "text": message["content"]}, *attachments]
        return body, images

    async def test_media_reviewers_receive_at_most_newest_eight_images(self):
        body, images = self.image_history_body(12)
        with patch("v0948_next.collective_solver.MEDIA_REVIEWERS", {"D16", "D9", "D13"}),                 patch.dict(os.environ):
            os.environ.pop("FUSION_MEDIA_REVIEWER_MAX_IMAGES", None)
            result = await self.run_request(body)
        self.assertEqual(result.status_code, 200)
        reviewers = [(actor, sent) for actor, sent in self.requests if actor != "d12"]
        self.assertCountEqual([actor for actor, _ in reviewers], ["d16", "d9", "d13"])
        for actor, sent in reviewers:
            with self.subTest(actor=actor):
                content = sent["messages"][1]["content"]
                self.assertEqual(content[:-1], images[-8:])
                self.assertEqual(content[-1]["type"], "text")
                self.assertIn("only the 8 most recent of 12 images", content[-1]["text"])
                self.assertIn("the 4 earlier image(s) remain visible only to D12.", content[-1]["text"])
                self.assertIn("attached above if among the most recent images", content[-1]["text"])
        d12_requests = [sent for actor, sent in self.requests if actor == "d12"]
        self.assertEqual(len(d12_requests), 2)
        self.assertTrue(runtime.is_memo(d12_requests[0]))
        self.assertFalse(runtime.is_memo(d12_requests[1]))
        for sent in d12_requests:
            self.assertEqual(list(media_parts(sent["messages"])), images)

    async def test_media_reviewer_image_cap_env_override_and_zero(self):
        cap_key = "FUSION_MEDIA_REVIEWER_MAX_IMAGES"
        cases = (("4", 6, 4), ("0", 6, 0), (None, 3, 3), ("abc", 9, 8))
        for cap, count, expected_count in cases:
            with self.subTest(cap=cap), patch.dict(os.environ),                     patch("v0948_next.collective_solver.MEDIA_REVIEWERS", {"D16", "D9", "D13"}):
                if cap is None:
                    os.environ.pop(cap_key, None)
                else:
                    os.environ[cap_key] = cap
                self.requests.clear()
                body, images = self.image_history_body(count, task_id=f"image-cap-{cap}")
                result = await self.run_request(body)
                self.assertEqual(result.status_code, 200)
                reviewers = [(actor, sent) for actor, sent in self.requests if actor != "d12"]
                self.assertCountEqual([actor for actor, _ in reviewers], ["d16", "d9", "d13"])
                for actor, sent in reviewers:
                    with self.subTest(actor=actor):
                        system, user = sent["messages"]
                        content = user["content"]
                        if expected_count == 0:
                            self.assertIsInstance(content, str)
                            self.assertIn(MEDIA_SCOPE, system["content"])
                            self.assertIn(MEDIA_SCOPE, content)
                            continue
                        self.assertEqual(content[:-1], images[-expected_count:])
                        self.assertEqual(content[-1]["type"], "text")
                        if expected_count == count:
                            self.assertIn("attached above", content[-1]["text"])
                            self.assertNotIn("Reviewer media cap", content[-1]["text"])
                        else:
                            self.assertIn(f"only the {expected_count} most recent of {count} images",
                                          content[-1]["text"])

    async def test_media_with_nullable_tool_schema_keeps_full_panel(self):
        body = self.body()
        body["messages"][-1]["content"] = request()["messages"][0]["content"]
        schema = {"type": ["string", "null"]}
        body["tools"][0]["function"]["parameters"]["properties"]["command"] = schema
        result = await self.run_request(body)
        self.assertEqual(result.status_code, 200)
        self.assertEqual([actor for actor, _ in self.requests], ["d12", "d16", "d9", "d13", "d12"])
        memo_body = self.requests[0][1]
        self.assertEqual(memo_body["tools"], body["tools"])
        self.assertEqual(memo_body["tool_choice"], "none")
        self.assertEqual(self.executors()[0]["tools"], body["tools"])

    async def test_invalid_content_type_is_http_400_without_inference(self):
        gateway = importlib.import_module("fusion_terminal_server_v0948")
        with patch.object(gateway, "orchestrator", self.orchestrator), patch.dict(os.environ, {
                "FUSION_MULTIMODAL_ENABLED": "1", "FUSION_MAINTENANCE_FILE": ""}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),
                                         base_url="http://gateway") as client:
                for kind in ([], {}, ["image_url"], None, 7):
                    body = self.body()
                    body["messages"][-1]["content"] = [{"type": kind}]
                    response = await client.post("/v1/chat/completions", json=body)
                    self.assertEqual(response.status_code, 400)
                    self.assertEqual(response.json()["error"]["type"], "invalid_media")
        self.assertEqual(self.requests, [])

    async def test_compaction_with_media_drops_text_and_keeps_the_pixels(self):
        # Refusing outright used to leave any conversation holding a screenshot permanently
        # dead once it crossed the Executor's limit. It is compacted mechanically now: the
        # Analysts are never called (they cannot summarize pixels) and every message still
        # carrying an attachment survives verbatim.
        messages = request()["messages"] + [{"role": "user", "content": "continue"}] * 20
        original = deepcopy(messages)
        with patch.dict(os.environ, {"FUSION_COMPACT_OVER_LIMIT": "1"}):
            compacted, detail = await self.orchestrator._compact_context(messages)
        self.assertIsNotNone(compacted)
        self.assertEqual(detail["status"], "mechanical_media")
        self.assertEqual(detail["compaction_method"], "mechanical_media")
        self.assertEqual(self.requests, [])            # no analyst call was even attempted
        self.assertEqual(messages, original)           # the caller's list is not mutated
        self.assertGreater(detail["omitted_messages"], 0)
        self.assertTrue(has_media(compacted))          # the attachments are still there
        self.assertEqual(sum(1 for _ in media_parts(compacted)),
                         sum(1 for _ in media_parts(messages)))
        self.assertLess(len(compacted), len(messages))

    async def test_compaction_refuses_when_every_middle_message_is_media(self):
        messages = [{"role": "user", "content": "task"}]
        messages += [request()["messages"][0] for _ in range(20)]
        with patch.dict(os.environ, {"FUSION_COMPACT_OVER_LIMIT": "1"}):
            compacted, detail = await self.orchestrator._compact_context(messages)
        self.assertIsNone(compacted)
        self.assertEqual(detail["status"], "media_context_limit")
        self.assertEqual(self.requests, [])

    async def test_old_text_checkpoint_cannot_hide_later_added_media(self):
        store = RollingCompactCheckpointStore()
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "step"},
                    {"role": "user", "content": "old middle"}, {"role": "assistant", "content": "tail"}]
        store.save_build("task", messages, [messages[0], {"role": "system", "content": "summary"},
                                          messages[-1]], {"preserved_recent_messages": 1})
        messages[1] = request()["messages"][0]
        reused, detail = store.reuse("task", messages)
        self.assertIsNone(reused)
        self.assertEqual(detail["status"], "checkpoint_discarded_for_media")

    async def test_public_api_validates_media_before_dispatch_and_reports_gate(self):
        gateway = importlib.import_module("fusion_terminal_server_v0948")
        body = self.body()
        body["messages"][-1]["content"] = request()["messages"][0]["content"]
        marker = Path(self.tmp.name) / "maintenance"
        with patch.object(gateway, "orchestrator", self.orchestrator), patch.dict(os.environ, {
                "FUSION_MULTIMODAL_ENABLED": "1", "FUSION_MEDIA_PROBE_PYTHON": sys.executable,
                "FUSION_MAINTENANCE_FILE": str(marker)}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),
                                         base_url="http://gateway") as client:
                response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(gateway.admission.active_requests, 0)
                count = len(self.requests)
                invalid = deepcopy(body)
                invalid["mm_processor_kwargs"] = {"max_pixels": 9999999}
                response = await client.post("/v1/chat/completions", json=invalid)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(len(self.requests), count)
                marker.touch()
                response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["error"]["type"], "maintenance")
                self.assertEqual(len(self.requests), count)
                health = (await client.get("/health")).json()
                self.assertTrue(health["maintenance"])
                self.assertEqual(health["active_requests"], 0)
                self.assertTrue(health["multimodal"]["video"])
                marker.unlink()
                with patch.object(gateway, "MAX_REQUEST_BYTES", 8):
                    response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 413)
                self.assertEqual(len(self.requests), count)

    async def test_media_stream_and_clean_recovery_retain_native_attachment(self):
        gateway = importlib.import_module("fusion_terminal_server_v0948")
        body = self.body()
        attachment = part()
        body["messages"][-1]["content"] = [{"type": "text", "text": "Identify the shape"}, attachment]
        body["stream"] = True
        with patch.object(gateway, "orchestrator", self.orchestrator), patch.dict(os.environ, {
                "FUSION_MULTIMODAL_ENABLED": "1", "FUSION_MEDIA_PROBE_PYTHON": sys.executable,
                "FUSION_MAINTENANCE_FILE": ""}):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway.app),
                                         base_url="http://gateway") as client:
                with runtime.mock_stream_client(self.transport):
                    response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.text.rstrip().endswith("data: [DONE]"))
                self.assertEqual(gateway.admission.active_requests, 0)
        self.assertIn(body["messages"][-1], self.executors()[0]["messages"])
        from v0948_next.evidence_episode import StallDecision
        recovered = self.orchestrator._clean_recovery_messages(
            body["messages"], stall=StallDecision(admitted=True, reason="caller_reported",
                                                fingerprint="test", episode_id="test"),
            guidance="inspect visible facts", reasoned_repeat_used=False)
        self.assertIn(body["messages"][-1], recovered)


@unittest.skipUnless(Admission is not None, "admission ASGI tests require Starlette")
class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_gate_rejects_new_work_and_counts_until_response_close(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "maintenance"
            admission = Admission()
            accepted, release = asyncio.Event(), asyncio.Event()
            calls = []
            async def app(scope, receive, send):
                calls.append(scope["path"])
                await send({"type": "http.response.start", "status": 200, "headers": []})
                accepted.set()
                await release.wait()
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n"})
            middleware = InferenceAdmissionMiddleware(app, admission)
            async def receive():
                await asyncio.Future()
            sent = []
            async def send(message):
                sent.append(message)
            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
            with patch.dict(os.environ, {"FUSION_MAINTENANCE_FILE": str(marker)}):
                task = asyncio.create_task(middleware(scope, receive, send))
                await accepted.wait()
                self.assertEqual(admission.active_requests, 1)
                marker.touch()
                await middleware(scope, receive, send)
                self.assertEqual(sent[-2]["status"], 503)
                self.assertEqual(len(calls), 1)
                self.assertEqual(admission.active_requests, 1)
                release.set()
                await task
                self.assertEqual(admission.active_requests, 0)
                marker.unlink()
                await middleware(scope, receive, send)
                self.assertEqual(len(calls), 2)
                self.assertEqual(admission.active_requests, 0)

    async def test_errors_and_cancellation_release_once(self):
        for cancel in (False, True):
            admission = Admission()
            entered = asyncio.Event()
            async def app(scope, receive, send):
                entered.set()
                if cancel:
                    await asyncio.Future()
                raise RuntimeError("test failure")
            middleware = InferenceAdmissionMiddleware(app, admission)
            scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
            task = asyncio.create_task(middleware(scope, None, None))
            await entered.wait()
            if cancel:
                self.assertEqual(admission.active_requests, 1)
                task.cancel()
            with self.assertRaises(asyncio.CancelledError if cancel else RuntimeError):
                await task
            self.assertEqual(admission.active_requests, 0)


if __name__ == "__main__":
    unittest.main()
