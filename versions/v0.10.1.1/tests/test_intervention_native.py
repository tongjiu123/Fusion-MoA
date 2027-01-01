"""Private ASGI and mocked native-command contract tests; no network or models."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import httpx

from controlled_intervention.contracts import ExperimentProtocol, ResourceInventory, SnapshotManifest
from controlled_intervention.native import (
    NativeCommandDriver, NativeHarnessError, create_private_app, serve_private_session,
)


TOKEN = "offline-private-token"
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {
    "type": "object", "properties": {"text": {"type": "string"}}}}}]
CALLS = [{"id": "call_1", "type": "function", "function": {
    "name": "write_file", "arguments": '{ "text": "你好" }'}}]


def completion(content="<think>private reasoning</think>\nanswer", finish="tool_calls"):
    return {"id": "chatcmpl-fixture", "object": "chat.completion", "created": 1700000000,
            "model": "fixture-model", "choices": [{"index": 0, "message": {
                "role": "assistant", "content": content, "tool_calls": deepcopy(CALLS)},
                "finish_reason": finish}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}


class FakeSession:
    def __init__(self, payload=None, *, blocked=False, consumed=True):
        self.payload = payload or completion()
        self.blocked, self.consumed = blocked, consumed
        self.calls = []
        self.started = asyncio.Event()
        self.cancelled = False
        self.protocol_errors = []
        self.fixed_members = ("D16",)

    async def complete(self, body, stream_sink=None):
        self.calls.append((deepcopy(body), stream_sink is not None))
        self.started.set()
        try:
            if stream_sink:
                await stream_sink({"kind": "chunk", "data": {"choices": [{"delta": {
                    "content": "intermediate upstream output is not a second final answer"}}]}})
            if self.blocked:
                await asyncio.Event().wait()
            return SimpleNamespace(status_code=200, payload=deepcopy(self.payload),
                                   headers={"X-Upstream": "kept", "Content-Length": "1"})
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    def receipt(self):
        return {"consumed": self.consumed, "protocol_errors": list(self.protocol_errors)}


def request(**updates):
    return {"model": "fixture-model", "messages": [{"role": "user", "content": "task"}],
            "tools": deepcopy(TOOLS), "max_tokens": 123, "temperature": 0.65,
            "stream": True, "stream_options": {"include_usage": True}, **updates}


class PrivateAppTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.no_socket = patch("socket.socket", side_effect=AssertionError("offline tests cannot open sockets"))
        self.no_socket.start()
        self.addCleanup(self.no_socket.stop)

    async def client(self, fake, **kwargs):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_private_app(fake, TOKEN)),
                                  base_url="http://offline.test", **kwargs)
        self.addAsyncCleanup(client.aclose)
        return client

    async def test_all_paths_require_token_and_no_control_routes_exist(self):
        session = FakeSession()
        client = await self.client(session)
        for path in ("/v1/chat/completions", "/health", "/assignment", "/members", "/openapi.json"):
            for authorization in (None, "Bearer wrong", "Basic " + TOKEN):
                headers = {} if authorization is None else {"Authorization": authorization}
                response = await client.post(path, json=request(), headers=headers)
                self.assertEqual(response.status_code, 401)
        self.assertEqual(session.calls, [])
        for path in ("/assignment", "/members", "/session", "/receipt", "/openapi.json"):
            response = await client.post(path, json={"members": ["D9"]},
                                         headers={"Authorization": "Bearer " + TOKEN})
            self.assertEqual(response.status_code, 404)
        self.assertEqual(session.fixed_members, ("D16",))
        self.assertEqual(session.calls, [])
        response = await client.get("/health", headers={"Authorization": "Bearer " + TOKEN})
        self.assertEqual(response.status_code, 200)

    async def test_json_preserves_request_and_normalizes_final_tools(self):
        session = FakeSession()
        client = await self.client(session, headers={"Authorization": "Bearer " + TOKEN})
        body = request(stream=False, metadata={"members": ["D9"], "assignment": "not-a-setter"})
        response = await client.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(session.calls, [(body, False)])
        self.assertEqual(session.fixed_members, ("D16",))
        message = response.json()["choices"][0]["message"]
        self.assertEqual(message["content"], "answer")
        self.assertEqual(message["reasoning_content"], "private reasoning")
        self.assertEqual(message["tool_calls"], CALLS)
        self.assertEqual(response.headers["x-upstream"], "kept")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotEqual(response.headers["content-length"], "1")

    async def test_buffered_sse_preserves_stream_body_native_tools_length_and_usage(self):
        for content, finish, expected_content, expected_reasoning in (
            ("<think>private reasoning</think>\nanswer", "tool_calls", "answer", "private reasoning"),
            ("<think>unfinished", "length", "", "unfinished"),
        ):
            with self.subTest(finish=finish):
                session = FakeSession(completion(content, finish))
                client = await self.client(session, headers={"Authorization": "Bearer " + TOKEN})
                body = request()
                response = await client.post("/v1/chat/completions", json=body)
                self.assertEqual(session.calls, [(body, True)])
                self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
                frames = [part.removeprefix("data: ") for part in response.text.strip().split("\n\n")]
                self.assertEqual(frames[-1], "[DONE]")
                chunks = [json.loads(frame) for frame in frames[:-1]]
                choices = [choice for chunk in chunks for choice in chunk["choices"]]
                delta = choices[0]["delta"]
                self.assertEqual(delta["content"], expected_content)
                self.assertEqual(delta["reasoning_content"], expected_reasoning)
                self.assertEqual(delta["tool_calls"], [{**CALLS[0], "index": 0}])
                self.assertEqual(choices[-1]["finish_reason"], finish)
                self.assertEqual(chunks[-1]["usage"], session.payload["usage"])
                self.assertNotIn("intermediate upstream", response.text)

    async def test_usage_is_opt_in_and_upstream_errors_remain_json(self):
        session = FakeSession()
        client = await self.client(session, headers={"Authorization": "Bearer " + TOKEN})
        response = await client.post("/v1/chat/completions", json=request(stream_options={}))
        self.assertNotIn('"usage"', response.text)
        session.complete = AsyncMock(return_value=SimpleNamespace(status_code=503,
            payload={"error": {"type": "unavailable"}}, headers={}))
        response = await client.post("/v1/chat/completions", json=request())
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"]["type"], "unavailable")

    async def test_invalid_json_and_non_object_do_not_call_session(self):
        session = FakeSession()
        client = await self.client(session, headers={"Authorization": "Bearer " + TOKEN})
        for body in (b"{", b"[]", b"null"):
            response = await client.post("/v1/chat/completions", content=body)
            self.assertEqual(response.status_code, 400)
        self.assertEqual(session.calls, [])

    async def test_caller_cancellation_propagates_and_cancels_session(self):
        session = FakeSession(blocked=True)
        client = await self.client(session, headers={"Authorization": "Bearer " + TOKEN})
        task = asyncio.create_task(client.post("/v1/chat/completions", json=request()))
        await session.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(session.cancelled)

    async def test_asgi_disconnect_cancels_inflight_session(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                session = FakeSession(blocked=True)
                app = create_private_app(session, TOKEN)
                sent = []
                initial = True

                async def receive():
                    nonlocal initial
                    if initial:
                        initial = False
                        return {"type": "http.request", "body": json.dumps(request(stream=stream)).encode(),
                                "more_body": False}
                    await session.started.wait()
                    return {"type": "http.disconnect"}

                async def send(message):
                    sent.append(message)

                await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                           "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                           "query_string": b"", "root_path": "", "headers": [
                               (b"authorization", ("Bearer " + TOKEN).encode())],
                           "server": ("offline.test", 80), "client": ("127.0.0.1", 1)}, receive, send)
                self.assertTrue(session.cancelled)
                self.assertEqual(sent[0]["status"], 499)

    async def test_loopback_context_uses_fresh_token_and_closes_mocked_listener(self):
        servers = []

        class FakeServer:
            def __init__(self, config):
                self.config = config
                self.started = self.should_exit = False
                self.server_state = SimpleNamespace(connections=set(), tasks=set())
                self.servers = []
                servers.append(self)

            async def serve(self, sockets):
                self.started = True
                while not self.should_exit:
                    await asyncio.sleep(0.001)

        listeners = [MagicMock(), MagicMock()]
        for listener in listeners:
            listener.getsockname.return_value = ("127.0.0.1", 45678)
        tokens = []
        with patch("uvicorn.Server", FakeServer), patch("socket.socket", side_effect=listeners):
            for _ in range(2):
                async with serve_private_session(FakeSession()) as endpoint:
                    self.assertEqual(endpoint["base_url"], "http://127.0.0.1:45678/v1")
                    tokens.append(endpoint["token"])
        self.assertNotEqual(tokens[0], tokens[1])
        self.assertTrue(all(len(token) >= 32 for token in tokens))
        for listener in listeners:
            listener.bind.assert_called_once_with(("127.0.0.1", 0))
            listener.close.assert_called_once()
        for server in servers:
            self.assertTrue(server.should_exit)
            self.assertFalse(server.config.access_log)
            self.assertFalse(server.config.proxy_headers)


class NativeDriverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        workspace, native = root / "workspace", root / "harness_state"
        workspace.mkdir()
        native.mkdir()
        (native / "checkpoint.json").write_text('{"native_checkpoint": true}')
        (root / "request.json").write_text(json.dumps(request()))
        protocol = ExperimentProtocol(
            schema_version="fusion.intervention.protocol.v1", protocol_id=uuid4(), run_id=uuid4(),
            group_id=uuid4(), decision={"registration_id": uuid4(), "external_request_index": 3,
                "selected_before_outcome": True, "pending_tool_operations": 0, "native_harness_checkpoint": True},
            randomization="complete_block_random_permutation", seed=17, remaining_agent_seconds=10,
            verifier_seconds=2, memo_condition="shared_precomputed", followup_policy="inherited_auto",
            domain="real_harness", authorized_isolated_research=True)
        self.manifest = SnapshotManifest(
            schema_version="fusion.intervention.snapshot.v1", snapshot_id=uuid4(), configuration_id=uuid4(),
            protocol=protocol, resources=ResourceInventory(declared_complete=True, quiescent=True,
                isolation="trusted_local_file_tools"), environment_id="offline-fixture",
            harness_adapter="native_command_v1", restore_supported=True, restore_checks=[], artifacts={})
        self.branch = {"workspace": workspace, "harness_state": native, "manifest": self.manifest,
                       "restored": True}
        self.session = FakeSession()
        self.qualification = uuid4()
        self.driver = NativeCommandDriver(["/trusted/native-harness", "--resume"],
            qualification_ref=self.qualification, validated_checkpoint_capability=True,
            trusted_file_scoped_tools=True)
        self.endpoint_exited = False
        self.command_calls = []
        self.receipt_updates = {}
        self.returncode = 0
        self.process = SimpleNamespace(pid=987654, wait=AsyncMock(return_value=0))

        @asynccontextmanager
        async def endpoint(session):
            self.assertIs(session, self.session)
            try:
                yield {"base_url": "http://127.0.0.1:45678/v1", "token": "not-on-disk"}
            finally:
                self.endpoint_exited = True

        async def command(*args, **kwargs):
            self.command_calls.append((args, kwargs))
            receipt = {"snapshot_id": str(self.manifest.snapshot_id), "external_request_index": 3,
                       "resumed_from_checkpoint": True, "loop_executed": True, "side_effects_confined": True,
                       **self.receipt_updates}
            Path(kwargs["env"]["FUSION_RESUME_RECEIPT"]).write_text(json.dumps(receipt))
            kwargs["stdout"].write(b"private stdout\n")
            kwargs["stderr"].write(b"private stderr\n")
            self.process.wait.return_value = self.returncode
            return self.process

        for name, value in (("socket.socket", AssertionError("offline tests cannot open sockets")),
                            ("controlled_intervention.native.serve_private_session", endpoint),
                            ("controlled_intervention.native.asyncio.create_subprocess_exec", command)):
            mocked = patch(name, side_effect=value) if isinstance(value, Exception) else patch(name, value)
            mocked.start()
            self.addCleanup(mocked.stop)
        self.kill = patch("controlled_intervention.native.os.killpg")
        self.kill_mock = self.kill.start()
        self.addCleanup(self.kill.stop)

    async def test_command_is_scoped_no_shell_secrets_and_private_receipt_matches(self):
        with patch.dict(os.environ, {"PATH": "/trusted/bin", "LANG": "C", "OPENAI_API_KEY": "secret",
                                    "HOME": "/unsafe/home", "HTTP_PROXY": "secret-proxy"}, clear=True):
            result = await self.driver.resume(self.branch, self.session, self.manifest)
        self.assertTrue(result["harness_resumed"])
        self.assertEqual(result["qualification_ref"], str(self.qualification))
        args, kwargs = self.command_calls[0]
        self.assertEqual(args, ("/trusted/native-harness", "--resume"))
        self.assertEqual(kwargs["cwd"], str(self.branch["workspace"].resolve()))
        self.assertTrue(kwargs["start_new_session"])
        self.assertNotIn("shell", kwargs)
        self.assertEqual(set(kwargs["env"]), {"PATH", "LANG", "HOME", "TMPDIR", "FUSION_MODEL_BASE_URL", "FUSION_MODEL_API_KEY",
            "FUSION_NATIVE_STATE", "FUSION_REQUEST_FILE", "FUSION_RESUME_RECEIPT"})
        self.assertEqual(kwargs["env"]["FUSION_NATIVE_STATE"], str(self.branch["harness_state"].resolve()))
        self.assertEqual(kwargs["env"]["HOME"], str(self.branch["harness_state"].resolve()))
        self.assertTrue(Path(kwargs["env"]["TMPDIR"]).is_dir())
        self.assertNotIn("not-on-disk", " ".join(args))
        for key in ("stdout_path", "stderr_path", "receipt_path"):
            path = Path(result[key])
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertNotIn("not-on-disk", path.read_text())
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
        self.assertTrue(self.endpoint_exited)
        self.assertEqual([call.args for call in self.kill_mock.call_args_list],
                         [(self.process.pid, signal.SIGTERM), (self.process.pid, signal.SIGKILL)])

    async def test_constructor_refuses_unqualified_or_shell_string(self):
        valid = {"qualification_ref": uuid4(), "validated_checkpoint_capability": True,
                 "trusted_file_scoped_tools": True}
        for change in ({"qualification_ref": "unverified"}, {"validated_checkpoint_capability": False},
                       {"trusted_file_scoped_tools": False}, {"trusted_file_scoped_tools": 1}):
            with self.subTest(change=change), self.assertRaises(NativeHarnessError):
                NativeCommandDriver(["command"], **{**valid, **change})
        for command in ("sh -c arbitrary", [], [""]):
            with self.assertRaises(NativeHarnessError):
                NativeCommandDriver(command, **valid)

    async def test_refuses_unsupported_domain_unrestored_or_other_adapter_before_start(self):
        for change in ("domain", "restored", "adapter"):
            branch = dict(self.branch)
            manifest = self.manifest.model_copy(deep=True)
            if change == "domain":
                manifest.protocol.domain = "synthetic"
            elif change == "restored":
                branch["restored"] = False
            else:
                manifest.harness_adapter = "stock-claude-not-qualified"
            with self.subTest(change=change), self.assertRaises(NativeHarnessError):
                await self.driver.resume(branch, self.session, manifest)
        self.assertEqual(self.command_calls, [])

    async def test_receipt_must_bind_checkpoint_and_attest_actual_loop(self):
        for updates in ({"snapshot_id": str(uuid4())}, {"external_request_index": 1},
                        {"external_request_index": True}, {"resumed_from_checkpoint": False},
                        {"loop_executed": False}, {"side_effects_confined": False}):
            self.receipt_updates = updates
            with self.subTest(updates=updates), self.assertRaises(NativeHarnessError):
                await self.driver.resume(self.branch, self.session, self.manifest)

    async def test_unconsumed_or_protocol_error_or_nonzero_is_not_resume_success(self):
        self.session.consumed = False
        with self.assertRaisesRegex(NativeHarnessError, "consume"):
            await self.driver.resume(self.branch, self.session, self.manifest)
        self.session.consumed = True
        self.session.protocol_errors = ["wrong-target"]
        with self.assertRaisesRegex(NativeHarnessError, "consume"):
            await self.driver.resume(self.branch, self.session, self.manifest)
        self.session.protocol_errors = []
        self.returncode = 9
        with self.assertRaisesRegex(NativeHarnessError, "status 9"):
            await self.driver.resume(self.branch, self.session, self.manifest)

    async def test_cancellation_during_spawn_reaps_only_owned_group_and_closes_endpoint(self):
        spawning, release = asyncio.Event(), asyncio.Event()

        async def slow_spawn(*_args, **_kwargs):
            spawning.set()
            await release.wait()
            return self.process

        with patch("controlled_intervention.native.asyncio.create_subprocess_exec", slow_spawn):
            task = asyncio.create_task(self.driver.resume(self.branch, self.session, self.manifest))
            await spawning.wait()
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertTrue(self.endpoint_exited)
        self.assertTrue(self.process.wait.await_count)
        self.assertEqual({call.args[0] for call in self.kill_mock.call_args_list}, {self.process.pid})

    async def test_timeout_terminates_running_owned_group_and_propagates(self):
        stopped = asyncio.Event()

        async def wait_for_exit():
            await stopped.wait()
            return -signal.SIGTERM

        self.manifest.protocol.remaining_agent_seconds = 0.01
        self.process.wait.side_effect = wait_for_exit
        self.kill_mock.side_effect = lambda *_args: stopped.set()
        with self.assertRaises(TimeoutError):
            await self.driver.resume(self.branch, self.session, self.manifest)
        self.assertTrue(stopped.is_set())
        self.assertTrue(self.endpoint_exited)
        self.assertEqual({call.args[0] for call in self.kill_mock.call_args_list}, {self.process.pid})


if __name__ == "__main__":
    unittest.main()
