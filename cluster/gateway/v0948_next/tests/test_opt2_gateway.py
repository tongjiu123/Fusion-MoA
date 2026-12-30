"""Option 2 gateway and bridge regressions with offline transports."""

import asyncio
from contextlib import nullcontext
from copy import deepcopy
import importlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import MappingProxyType, ModuleType, SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from v0948_next import bounded_cache
from v0948_next.analyst_coordinator import InMemoryCallKeyLedger


GATEWAY = Path(__file__).resolve().parents[2]
MESSAGES = [{"role": "user", "content": "Summarize the result."}]
USAGE = {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}


def completion(content, finish="stop"):
    return {"id": "completion", "created": 1, "choices": [{
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish,
    }], "usage": USAGE}


def live_chunk(delta, finish=None, usage=None):
    return {"id": "completion", "created": 1, "choices": [{
        "index": 0, "delta": delta, "finish_reason": finish,
    }], "usage": usage}


def optional_gateway_dependencies():
    """Use installed packages when available; stub only imports in offline unit tests."""
    modules = {}
    if find_spec("httpx") is None:
        httpx = ModuleType("httpx")
        httpx.AsyncClient = lambda **kwargs: SimpleNamespace(aclose=AsyncMock())
        httpx.TimeoutException = type("TimeoutException", (Exception,), {})
        httpx.RequestError = type("RequestError", (Exception,), {})
        modules["httpx"] = httpx

    if not all(find_spec(name) for name in ("fastapi", "starlette", "anyio")):
        fastapi = ModuleType("fastapi")

        class FastAPI:
            def __init__(self, **kwargs):
                pass

            def add_middleware(self, *args, **kwargs):
                pass

            def get(self, path):
                return lambda handler: handler

            post = get

        class StreamingResponse:
            def __init__(self, body_iterator, **kwargs):
                self.body_iterator = body_iterator

        class JSONResponse:
            def __init__(self, content, status_code, headers=None):
                self.status_code = status_code
                self.body = json.dumps(content).encode()

            async def __call__(self, scope, receive, send):
                await send({"type": "http.response.start", "status": self.status_code})
                await send({"type": "http.response.body", "body": self.body})

        fastapi.FastAPI = FastAPI
        fastapi.Request = object
        responses = ModuleType("fastapi.responses")
        responses.JSONResponse = JSONResponse
        responses.StreamingResponse = StreamingResponse
        modules.update({"fastapi": fastapi, "fastapi.responses": responses})
        if find_spec("starlette") is None or find_spec("anyio") is None:
            modules.update({"starlette": ModuleType("starlette"), "starlette.responses": responses})
    return patch.dict(sys.modules, modules) if modules else nullcontext()


class Opt2GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.real_asgi = all(find_spec(name) for name in ("fastapi", "starlette", "anyio"))
        self.enter_context(optional_gateway_dependencies())
        self.directory = self.enter_context(TemporaryDirectory(dir=GATEWAY))
        self.enter_context(patch.dict(os.environ, {
            "FUSION_RUNS_DIR": self.directory,
            "FUSION_TRACE_PATH": str(Path(self.directory) / "trace.jsonl"),
        }))
        spec = spec_from_file_location("opt2_gateway_server", GATEWAY / "fusion_terminal_server_v0948.py")
        self.server = module_from_spec(spec)
        spec.loader.exec_module(self.server)
        self.addAsyncCleanup(self.server.orchestrator.aclose)
        self.enter_context(patch.object(self.server.capture, "ENABLED", False))
        self.gateway = self.server.orchestrator

    def enter_context(self, manager):
        # Use addCleanup so the tests also run on the system's Python 3.9.
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    async def request_stream(self, *, use_tools=False, include_usage=True):
        body = {"model": self.server.MODEL_SOLO, "messages": MESSAGES, "stream": True,
                "stream_options": {"include_usage": include_usage}, "enable_thinking": False}
        if use_tools:
            body["tools"] = [{"type": "function", "function": {"name": "read"}}]

        async def stream():
            yield json.dumps(body).encode()

        return await self.server.chat(SimpleNamespace(stream=stream))

    async def test_live_generations_cannot_emit_duplicate_terminal_chunks(self):
        async def complete(*args, stream_sink, **kwargs):
            for generation, chunk in [
                ("first", live_chunk({"role": "assistant", "content": "Visible answer"},
                                     finish="length", usage={"total_tokens": 123})),
                ("first", {"choices": [], "usage": {"total_tokens": 123}}),
                ("recovery", live_chunk({"content": "Hidden retry delta"}, finish="length")),
            ]:
                await stream_sink({"kind": "chunk", "generation": generation, "data": chunk})
            return SimpleNamespace(status_code=200, payload=completion("Visible answer"))

        for use_tools, include_usage in ((False, True), (True, True), (False, False)):
            with self.subTest(use_tools=use_tools, include_usage=include_usage):
                with patch.object(self.gateway, "complete", side_effect=complete) as call:
                    response = await self.request_stream(use_tools=use_tools, include_usage=include_usage)
                    await asyncio.sleep(0)
                    call.assert_not_called()
                    frames = [frame async for frame in response.body_iterator]

                self.assertEqual(frames[-1], b"data: [DONE]\n\n")
                chunks = [json.loads(frame[6:]) for frame in frames[:-1]]
                choices = [choice for chunk in chunks for choice in chunk["choices"]]
                self.assertEqual([choice["finish_reason"] for choice in choices if choice["finish_reason"]], ["stop"])
                self.assertEqual([choice["delta"]["content"] for choice in choices
                                  if "content" in choice["delta"]], ["Visible answer"])
                self.assertEqual([chunk["usage"] for chunk in chunks if "usage" in chunk],
                                 [USAGE] if include_usage else [])
                self.assertFalse(next(choice for choice in choices if choice["finish_reason"])["delta"])

    async def test_empty_non_tool_stream_can_deliver_recovered_answer(self):
        async def complete(*args, stream_sink, **kwargs):
            await stream_sink({"kind": "chunk", "generation": "first",
                               "data": live_chunk({"role": "assistant"}, finish="length")})
            return SimpleNamespace(status_code=200, payload=completion("Recovered answer"))

        with patch.object(self.gateway, "complete", side_effect=complete):
            response = await self.request_stream()
            frames = [frame async for frame in response.body_iterator]
        self.assertIn(b"Recovered answer", b"".join(frames))
        self.assertEqual(b"".join(frames).count(b'"role":"assistant"'), 1)

    async def test_admitted_request_uses_the_same_body_cap_and_error(self):
        async def stream():
            yield b"123"
            yield b"45"
            self.fail("read beyond the oversize body chunk")

        with patch.object(self.server, "MAX_REQUEST_BYTES", 4):
            response = await self.server.chat(SimpleNamespace(stream=stream))
        self.assertEqual(response.status_code, 413)
        self.assertEqual(json.loads(response.body)["error"]["code"], "request_too_large")

    async def blocking_completion(self, stream_sink, started, cleaned):
        await stream_sink({"kind": "chunk", "generation": "first",
                           "data": live_chunk({"content": "text"})})
        started.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            cleaned.set()

    async def test_asyncio_fallback_waits_for_cleanup_on_cancel(self):
        started, cleaned = asyncio.Event(), asyncio.Event()

        async def complete(*args, stream_sink, **kwargs):
            await self.blocking_completion(stream_sink, started, cleaned)

        with patch.object(self.server, "anyio", None), patch.object(self.gateway, "complete", side_effect=complete):
            response = await self.request_stream()

            async def consume():
                async for frame in response.body_iterator:
                    pass

            task = asyncio.create_task(consume())
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(cleaned.is_set())

    async def test_asgi_disconnect_while_sending_closes_generator_and_awaits_cleanup(self):
        if not self.real_asgi:
            self.skipTest("ASGI disconnect integration requires AnyIO and Starlette")
        started, cleaned, sending = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def complete(*args, stream_sink, **kwargs):
            await self.blocking_completion(stream_sink, started, cleaned)

        async def send(message):
            if message["type"] == "http.response.body":
                sending.set()
                await asyncio.Future()

        async def receive():
            await sending.wait()
            return {"type": "http.disconnect"}

        with patch.object(self.gateway, "complete", side_effect=complete):
            response = await self.request_stream()
            await asyncio.wait_for(response({"type": "http"}, receive, send), 1)
        self.assertTrue(cleaned.is_set())

    async def test_executor_caps_token_fields_and_preserves_lower_limits(self):
        client = SimpleNamespace(post=AsyncMock(return_value=SimpleNamespace(
            status_code=200, json=lambda: completion("answer"),
        )))
        with patch.object(self.gateway, "client", client), patch.object(self.gateway, "executor_max_tokens", 100):
            for controls, expected in [
                ({}, {"max_tokens": 100}),
                ({"max_tokens": 200, "max_completion_tokens": 300}, {"max_tokens": 100, "max_completion_tokens": 100}),
                ({"max_completion_tokens": 23}, {"max_completion_tokens": 23}),
                ({"max_tokens": 20}, {"max_tokens": 20}),
            ]:
                with self.subTest(controls=controls):
                    await self.gateway._call_executor(controls, MESSAGES, public_model="public")
                    upstream = client.post.await_args.kwargs["json"]
                    self.assertEqual({key: upstream[key] for key in ("max_tokens", "max_completion_tokens")
                                      if key in upstream}, expected)

    async def test_recovery_removes_thinking_controls_and_overriding_token_limit(self):
        call_executor = AsyncMock(return_value=(200, completion("Recovered")))
        controls = {"max_tokens": 9000, "max_completion_tokens": 9000, "reasoning_effort": "high",
                    "thinking": {"type": "enabled"}, "thinking_token_budget": 8000}
        extra = {"reasoning_effort": "high", "thinking_token_budget": 8000, "top_k": 8}
        for template, extra_body in [
            (MappingProxyType({"enable_thinking": True, "other": True}), MappingProxyType(extra)),
            (["invalid template kwargs"], 123),
        ]:
            body = {**controls, "chat_template_kwargs": template, "extra_body": extra_body}
            with self.subTest(body=body), patch.object(self.gateway, "_call_executor", call_executor):
                status, _, info = await self.gateway._recover_output_contract(
                    body, MESSAGES, public_model="public",
                    original_status_code=200, original_payload=completion(""),
                )
                self.assertEqual((status, info["status"]), (200, "recovered"))
                upstream = call_executor.await_args.args[0]
                self.assertEqual(upstream["max_tokens"], self.gateway.output_recovery_max_tokens)
                self.assertFalse(upstream["chat_template_kwargs"]["enable_thinking"])
                self.assertTrue(upstream.keys().isdisjoint({
                    "max_completion_tokens", "reasoning_effort", "thinking_token_budget", "thinking",
                }))
                if isinstance(extra_body, MappingProxyType):
                    self.assertEqual(upstream["extra_body"], {"top_k": 8})
                    self.assertTrue(upstream["chat_template_kwargs"]["other"])
                    self.assertEqual(extra_body, extra)

    async def test_consult_memo_drops_stop_and_caller_token_limits(self):
        client = SimpleNamespace(post=AsyncMock(return_value=SimpleNamespace(
            status_code=200, json=lambda: completion("Memo"),
        )))
        profiles = {"proposal": {"max_tokens": 32}, "reviewers": {}}
        body = {"max_tokens": 9000, "max_completion_tokens": 8000, "stop": ["Memo"]}
        from v0948_next import gateway_integration

        with patch.object(self.gateway, "client", client), \
                patch.object(self.gateway, "proposal_review_profiles", profiles), \
                patch.object(gateway_integration, "collect_candidates", AsyncMock(return_value=[])):
            await self.gateway._consult_review(body, MESSAGES, MESSAGES, public_model="public",
                                               task_id="test", deadline=time.monotonic() + 1)
        memo = client.post.await_args.kwargs["json"]
        self.assertEqual(memo["max_tokens"], 32)
        self.assertNotIn("max_completion_tokens", memo)
        self.assertNotIn("stop", memo)

    async def test_executor_propagates_errors_at_unterminated_eof(self):
        from v0948_next import gateway_base

        error = {"error": {"message": "upstream failed", "type": "error"}}
        for delimiter in ([], [""]):
            async def lines():
                for line in ["data: " + json.dumps(error), *delimiter]:
                    yield line

            upstream_response = SimpleNamespace(status_code=200, aiter_lines=lines)
            stream_context = AsyncMock()
            stream_context.__aenter__.return_value = upstream_response
            client = SimpleNamespace(stream=lambda *args, **kwargs: stream_context, aclose=AsyncMock())
            sink = AsyncMock()
            with patch.object(gateway_base.httpx, "AsyncClient", return_value=client):
                result = await self.gateway._call_executor_stream({}, public_model="public", stream_sink=sink)
            self.assertEqual(result, (502, error))
            sink.assert_not_called()
            client.aclose.assert_awaited_once()

    async def test_compaction_budgets_use_each_requests_error(self):
        def error(limit):
            return {"error": {"message": f"maximum context length is {limit} tokens, requested 1000 output tokens"}}

        async def compact(payload, messages):
            self.assertTrue(self.gateway._is_context_length_error(400, payload))
            await asyncio.sleep(0)
            return await self.gateway._compact_context(messages, error_payload=payload)

        first, second = error(32000), error(64000)
        with patch.dict(os.environ, {"FUSION_COMPACT_OVER_LIMIT": "1"}), \
                patch.object(self.gateway, "_last_resort", side_effect=lambda messages, budget, *args: budget):
            budgets = await asyncio.gather(compact(first, MESSAGES), compact(second, []))
        self.assertEqual(budgets, [self.gateway._context_budget(first), self.gateway._context_budget(second)])
        self.assertNotEqual(*budgets)
        self.assertFalse(hasattr(self.gateway, "_last_context_payload"))

    async def test_managed_d12_only_compaction_accepts_the_request_error(self):
        from gateway_server import configure_managed_d12_only

        self.gateway.panel_strategy = "proposal_review"
        configure_managed_d12_only(self.gateway)
        compacted, info = await self.gateway._compact_context(MESSAGES, error_payload={"error": {}})
        self.assertIsNone(compacted)
        self.assertEqual(info["status"], "aux_unavailable")

    async def test_all_five_task_stores_expire_and_stay_bounded(self):
        clock = SimpleNamespace(now=0)
        cache_clock = SimpleNamespace(monotonic=lambda: clock.now)
        ledger = InMemoryCallKeyLedger()
        maps = [
            self.gateway._last_soft_stall_round,
            self.gateway._hard_episode_by_task,
            self.gateway._compact_checkpoints._checkpoints,
        ]
        tasks = self.gateway._initial_panel_tasks
        with patch.object(bounded_cache, "time", cache_clock):
            for index in range(4097):
                key = f"{index:064x}"
                for store in maps:
                    store[key] = index
                tasks.add(key)
                self.assertTrue(ledger.consume_once(key))
            zero, last = f"{0:064x}", f"{4096:064x}"
            for store in [*maps, tasks, ledger._consumed]:
                self.assertEqual(len(store), 4096)
                self.assertNotIn(zero, store)
                self.assertIn(last, store)
            self.assertFalse(ledger.consume_once(last))
            clock.now = 7200
            for store in [*maps, tasks, ledger._consumed]:
                self.assertNotIn(last, store)
                self.assertEqual(len(store), 0)
            self.assertTrue(ledger.consume_once(last))


class Opt2CacheTests(unittest.TestCase):
    def test_reads_change_eviction_order_without_renewing_ttl(self):
        clock = SimpleNamespace(now=0)
        with patch.object(bounded_cache, "time", SimpleNamespace(monotonic=lambda: clock.now)):
            store = bounded_cache.BoundedTTLDict(max_entries=2, ttl_seconds=10)
            store["old"] = 1
            clock.now = 1
            store["cold"] = 2
            self.assertEqual(store["old"], 1)
            store["new"] = 3
            self.assertNotIn("cold", store)
            clock.now = 10
            self.assertNotIn("old", store)
            self.assertEqual(store.pop("new"), 3)
            self.assertEqual(len(store), 0)
def _load_opt2_bridge_module(name):
    bridge = Path(__file__).resolve().parents[2] / "adapters" / "claude_bridge"
    spec = spec_from_file_location("opt2_bridge_" + name, bridge / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _opt2_bridge_handler():
    optional_logger = nullcontext()
    if find_spec("litellm") is None:
        logger = ModuleType("litellm.integrations.custom_logger")
        logger.CustomLogger = object
        optional_logger = patch.dict(sys.modules, {logger.__name__: logger})
    with optional_logger, patch.dict(os.environ, {"FUSION_TERMINAL_COMPAT": "0"}):
        return _load_opt2_bridge_module("callback").AnthropicHeartbeat()


class Opt2BridgeTests(unittest.IsolatedAsyncioTestCase):
    request = {"proxy_server_request": {"url": "https://bridge.invalid/v1/messages"}}
    comment = b": keep-alive\n\n"
    message_start = b'event: message_start\ndata: {"type":"message_start"}\n\n'
    ping = b'event: ping\ndata: {"type":"ping"}\n\n'

    def test_metadata_is_forwarded_without_a_task_id(self):
        handler = _opt2_bridge_handler()
        for metadata in ({}, {"task_id": ""}):
            with self.subTest(metadata=metadata):
                existing_metadata = {"existing": "keep"}
                metadata = {
                    **metadata, "served_as": "model-alias", "moa": {"mode": "panel_once"},
                }
                outgoing = {"messages": [], "metadata": existing_metadata,
                            "extra_body": {"seed": 2, "moa": {"mode": "auto"}}}
                kwargs = {
                    "litellm_params": {"custom_llm_provider": "openai", "proxy_server_request": {
                        "body": {"metadata": metadata},
                    }},
                    "additional_args": {"complete_input_dict": outgoing},
                }
                with patch.dict(os.environ, {"FUSION_TERMINAL_COMPAT": "0"}):
                    handler.log_pre_api_call("model", [], kwargs)
                self.assertEqual(outgoing["metadata"], {"existing": "keep", "served_as": "model-alias"})
                self.assertEqual(outgoing["extra_body"], {"seed": 2, "moa": {"mode": "panel_once"}})
                self.assertEqual(existing_metadata, {"existing": "keep"})

    async def test_comment_precedes_real_event_and_ping_follows_it(self):
        upstream_comment = b": upstream keep-alive\n\n"

        async def upstream():
            yield upstream_comment
            yield self.message_start

        real_wait = asyncio.wait
        polls = iter((True, False, True, False, True, False))

        async def wait(tasks, *, timeout):
            if next(polls):
                return set(), tasks
            return await real_wait(tasks, timeout=timeout)

        with patch.object(asyncio, "wait", side_effect=wait):
            hook = _opt2_bridge_handler().async_post_call_streaming_iterator_hook
            frames = [frame async for frame in hook(None, upstream(), self.request)]
        self.assertEqual(frames, [self.comment, upstream_comment, self.comment, self.message_start, self.ping])

    async def test_upstream_failure_before_message_start_has_only_comment(self):
        async def read():
            raise RuntimeError("upstream failed")

        async def upstream():
            yield await read()

        real_wait = asyncio.wait
        polls = iter((True, False))

        async def wait(tasks, *, timeout):
            if next(polls):
                return set(), tasks
            return await real_wait(tasks, timeout=timeout)

        with patch.object(asyncio, "wait", side_effect=wait):
            hook = _opt2_bridge_handler().async_post_call_streaming_iterator_hook
            stream = hook(None, upstream(), self.request)
            self.assertEqual(await stream.__anext__(), self.comment)
            with self.assertRaisesRegex(RuntimeError, "upstream failed"):
                await stream.__anext__()

    async def test_cleanup_closes_upstream_if_cancelled_read_fails(self):
        reading = asyncio.Event()
        pending = None

        class Upstream:
            def __aiter__(self):
                return self

            async def __anext__(self):
                reading.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    raise RuntimeError("upstream cleanup failed") from None

        async def timeout(tasks, **_):
            nonlocal pending
            pending, = tasks
            await reading.wait()
            return set(), tasks

        upstream = Upstream()
        upstream.aclose = AsyncMock()
        hook = _opt2_bridge_handler().async_post_call_streaming_iterator_hook
        stream = hook(None, upstream, self.request)
        with patch.object(asyncio, "wait", side_effect=timeout):
            self.assertEqual(await stream.__anext__(), self.comment)
            await stream.aclose()
        upstream.aclose.assert_awaited_once()
        self.assertTrue(pending.done())

    def test_split_mixed_delta_keeps_terminal_fields_once(self):
        adapters = "litellm.llms.anthropic.experimental_pass_through.adapters"
        route_name = "_route_openai_thinking_to_responses_api_if_needed"
        handler_name = "LiteLLMMessagesToCompletionTransformationHandler"
        runtime_stubs = nullcontext()

        if find_spec("litellm") is None:
            class Splitter:
                @staticmethod
                def _split(chunk):
                    content = deepcopy(chunk)
                    content.choices[0].finish_reason = None
                    terminal = deepcopy(chunk)
                    terminal.choices[0].delta = SimpleNamespace()
                    return [content, terminal]

            handler = type("Handler", (), {route_name: staticmethod(lambda *args, **kwargs: None)})
            litellm = ModuleType("litellm")
            handler_module = ModuleType(adapters + ".handler")
            setattr(handler_module, handler_name, handler)
            streaming_module = ModuleType(adapters + ".streaming_iterator")
            streaming_module._CombinedChunkSplitter = Splitter
            runtime_stubs = patch.dict(sys.modules, {module.__name__: module for module in (
                litellm, handler_module, streaming_module,
            )})
        else:
            handler = getattr(importlib.import_module(adapters + ".handler"), handler_name)
            Splitter = importlib.import_module(adapters + ".streaming_iterator")._CombinedChunkSplitter

        usage = SimpleNamespace(total_tokens=4)
        choice = SimpleNamespace(finish_reason="tool_calls", delta=SimpleNamespace(
            reasoning_content="thinking", content="answer", tool_calls=["first", "second"],
        ))
        chunk = SimpleNamespace(choices=[choice], usage=usage)
        compat = _load_opt2_bridge_module("stream_compat")
        for has_finish_chunk in (False, True):
            with self.subTest(has_finish_chunk=has_finish_chunk):
                splitter = Splitter.__dict__["_split"] if has_finish_chunk else staticmethod(lambda part: [part])
                with runtime_stubs, patch.object(Splitter, "_split", splitter), \
                        patch.object(handler, route_name, handler.__dict__[route_name]):
                    compat.install()
                    result = Splitter._split(chunk)
                self.assertEqual(len(result), 4 + int(has_finish_chunk))
                first, second, third, fourth, *_ = [part.choices[0].delta for part in result]
                self.assertEqual(first.reasoning_content, "thinking")
                self.assertEqual(second.content, "answer")
                self.assertEqual(third.tool_calls, ["first"])
                self.assertEqual(fourth.tool_calls, ["second"])
                self.assertEqual([part.choices[0].finish_reason for part in result],
                                 [None] * (len(result) - 1) + ["tool_calls"])
                self.assertEqual([part.usage for part in result], [None] * (len(result) - 1) + [usage])
                self.assertEqual(chunk.usage, usage)
                self.assertEqual(choice.finish_reason, "tool_calls")


class Opt2AdmissionTests(unittest.IsolatedAsyncioTestCase):
    def load_admission(self):
        spec = spec_from_file_location("opt2_admission", GATEWAY / "v0948_next" / "admission.py")
        module = module_from_spec(spec)
        overrides = {
            "FUSION_MAX_REQUEST_BYTES": "4",
            "FUSION_MAX_ACTIVE_REQUESTS": "1",
            "FUSION_MAX_QUEUED_REQUESTS": "0",
            "FUSION_QUEUE_TIMEOUT_SECONDS": "0",
        }
        with optional_gateway_dependencies(), patch.dict(os.environ, overrides):
            spec.loader.exec_module(module)
            admission = module.Admission()
        return module, admission

    async def test_oversize_body_stops_receiving_and_releases_simultaneously_acquired_slot(self):
        module, admission = self.load_admission()
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
        await admission.slots.acquire()
        reads = 0
        sent = []

        async def receive():
            nonlocal reads
            reads += 1
            if reads == 1:
                return {"type": "http.request", "body": b"123", "more_body": True}
            self.assertEqual(reads, 2, "read beyond the oversize body chunk")
            admission.slots.release()
            return {"type": "http.request", "body": b"45", "more_body": True}

        async def send(message):
            sent.append(message)

        async def app(scope, receive, send):
            self.fail("oversize request reached the app")

        with patch.dict(os.environ, {"FUSION_MAINTENANCE_FILE": ""}):
            await asyncio.wait_for(module.InferenceAdmissionMiddleware(app, admission)(scope, receive, send), 1)
        self.assertEqual(reads, 2)
        self.assertEqual(sent[0]["status"], 413)
        self.assertEqual(json.loads(sent[1]["body"]), {"error": {
            "message": "request body exceeds maximum allowed size",
            "type": "invalid_request_error",
            "code": "request_too_large",
        }})
        self.assertFalse(admission.slots.locked())
        self.assertEqual((admission.queued_requests, admission.active_requests), (0, 0))

    async def test_body_at_limit_is_replayed(self):
        module, admission = self.load_admission()
        scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions"}
        await admission.slots.acquire()
        body_chunks = [
            {"type": "http.request", "body": b"12", "more_body": True},
            {"type": "http.request", "body": b"34", "more_body": False},
        ]
        buffered = iter(body_chunks)
        observed = []

        async def receive():
            message = next(buffered, None)
            if message is not None:
                return message
            admission.slots.release()
            await asyncio.Future()

        async def app(scope, receive, send):
            observed.extend([await receive(), await receive()])

        with patch.dict(os.environ, {"FUSION_MAINTENANCE_FILE": ""}):
            await asyncio.wait_for(module.InferenceAdmissionMiddleware(app, admission)(scope, receive, None), 1)
        self.assertEqual(observed, body_chunks)
        self.assertFalse(admission.slots.locked())


class Opt2NormalizationTests(unittest.TestCase):
    def test_implicit_thinking_only_without_separate_reasoning(self):
        from v0948_next.response_normalizer import normalize_message

        answer = "The closing tag is </think>, followed by text."
        message = {"content": answer, "reasoning_content": "Parsed reasoning"}
        self.assertEqual(normalize_message(message, allow_implicit_thinking=True), message)
        for reasoning in ({}, {"reasoning_content": ""}):
            with self.subTest(reasoning=reasoning):
                self.assertEqual(normalize_message({
                    "content": "Implicit thinking</think> Actual answer", **reasoning,
                }, allow_implicit_thinking=True)["content"], "Actual answer")
        self.assertEqual(normalize_message({
            "content": "<think>Explicit thinking</think> Actual answer",
            "reasoning_content": "Parsed reasoning",
        }, allow_implicit_thinking=True), {
            "content": "Actual answer", "reasoning_content": "Parsed reasoning",
        })

    def test_reasoning_effort_preserves_high_and_normalizes_case_and_whitespace(self):
        from v0948_next.request_controls import normalize_request_body

        for supplied, expected in [("high", "high"), (" HIGH ", "high"), ("Medium", "medium"), ("Low", "low")]:
            with self.subTest(supplied=supplied):
                top_level = normalize_request_body({"reasoning_effort": supplied})
                self.assertEqual(top_level["reasoning_effort"], expected)
                self.assertEqual(top_level["chat_template_kwargs"]["reasoning_effort"], expected)
                nested = normalize_request_body({"chat_template_kwargs": {"reasoning_effort": supplied}})
                self.assertEqual(nested["chat_template_kwargs"]["reasoning_effort"], expected)

    def test_large_media_is_projected_before_evidence_serialization_and_fingerprinting(self):
        from v0948_next import evidence_episode, evidence_snapshot
        from v0948_next.multimodal import project_media

        url = "data:image/png;base64," + "AAAA" * 600_000
        image = {"type": "image_url", "image_url": {"url": url}}
        action = {"role": "assistant", "content": [image]}
        observation = {"role": "user", "content": [image]}
        projected_action = project_media(action)
        projected_observation = project_media(observation)
        self.assertEqual(evidence_episode.action_projection(action), projected_action)
        self.assertEqual(evidence_episode.observation_projection(observation), projected_observation)
        for module in (evidence_episode, evidence_snapshot):
            with self.subTest(module=module.__name__):
                self.assertEqual(module._message_ref(1, observation), module._message_ref(1, projected_observation))
        named_observation = {"role": "tool", "name": "view", "content": [image]}
        messages = [action, named_observation, action, named_observation]
        stall = evidence_snapshot.evaluate_collaboration_gate_v093(messages)
        self.assertTrue(stall.admitted)
        recovered = evidence_snapshot.recovery_evidence(messages, stall)
        self.assertEqual(recovered["repeated_observation"]["content"], projected_observation["content"])
        self.assertEqual(recovered["stalled_action"], projected_action)
        self.assertLess(len(json.dumps(recovered)), 4096)
        self.assertEqual(observation["content"][0]["image_url"]["url"], url)

    def test_reasoning_shim_config_port(self):
        path = GATEWAY / "config" / "gateway.template.json"
        self.assertEqual(json.loads(path.read_text())["FUSION_PORT"], "19036")

    def test_validated_media_projection_reuses_reference_without_rehashing(self):
        from v0948_next import evidence_episode, evidence_snapshot, multimodal

        url = "data:image/png;base64," + "AAAA" * 600_000
        body = {"messages": [{"role": "tool", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
        original_json = json.dumps(body)
        expected = multimodal.project_media(body["messages"][0])
        with patch.dict(os.environ, {"FUSION_MULTIMODAL_ENABLED": "1"}), \
                patch.object(multimodal, "_probe", return_value={"width": 32, "height": 32}):
            multimodal.validate_media(body)
        self.assertEqual(json.dumps(body), original_json)
        message = deepcopy(body["messages"][0])
        with patch.object(multimodal, "_reference", side_effect=AssertionError("media rehashed")):
            self.assertEqual(evidence_episode.observation_projection(message), expected)
            self.assertEqual(evidence_snapshot._message_ref(0, message), evidence_snapshot._message_ref(0, expected))
