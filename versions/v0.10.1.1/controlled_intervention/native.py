"""Optional private transport for an already-qualified native checkpoint driver.

This is not a stock Harbor/Claude resume implementation or an OS sandbox. The
external command and its file-scoped tools must already be trusted and qualified
to restore the captured native checkpoint. Attestations are not independent proof
of confinement. Production Gateway and Claude bridge entry points are untouched.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from copy import deepcopy
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import stat
import time
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from v0948_next.request_controls import request_uses_thinking
from v0948_next.response_normalizer import normalize_completion_payload
from .contracts import ResumeProtocolError


class NativeHarnessError(ResumeProtocolError):
    """An external driver did not satisfy the qualified resume contract."""


def _error(kind, message, status):
    return JSONResponse({"error": {"type": kind, "message": message}}, status_code=status)


class _BearerOnly:
    """Authenticate even unknown paths; no unauthenticated discovery surface."""

    def __init__(self, app, token):
        self.app = app
        self.expected = ("Bearer " + token).encode("utf-8")

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            values = [value for key, value in scope.get("headers", ())
                      if key.lower() == b"authorization"]
            if len(values) != 1 or not secrets.compare_digest(values[0], self.expected):
                response = _error("unauthorized", "private session bearer token required", 401)
                response.headers["WWW-Authenticate"] = "Bearer"
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def _discard_event(_event):
    # The inherited orchestrator merges streamed chunks into its final result.
    # Supplying a sink preserves upstream stream semantics without publishing
    # intermediate attempts, recovery output or private progress information.
    pass


async def _complete_connected(session, request, body):
    async def disconnected():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    completion = asyncio.create_task(session.complete(
        body, stream_sink=_discard_event if body.get("stream") is True else None))
    disconnect = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait({completion, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        if completion in done:
            return completion.result()
        return None
    finally:
        for task in (completion, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(completion, disconnect, return_exceptions=True)


def _buffered_sse(payload, body):
    """Serialize the normalized final result, not an alternate model execution."""
    envelope = {key: payload[key] for key in ("id", "created", "model", "system_fingerprint")
                if key in payload}
    envelope.setdefault("id", "chatcmpl-" + uuid4().hex)
    envelope.setdefault("created", int(time.time()))
    envelope.setdefault("model", body.get("model", "Fusion-MOA"))
    envelope["object"] = "chat.completion.chunk"
    chunks = []
    for ordinal, choice in enumerate(payload.get("choices", [])):
        index = choice.get("index", ordinal)
        message = choice.get("message") or {}
        delta = {key: deepcopy(message[key]) for key in
                 ("role", "content", "reasoning_content", "refusal", "function_call") if key in message}
        delta.setdefault("role", "assistant")
        if isinstance(message.get("tool_calls"), list):
            delta["tool_calls"] = [{**deepcopy(call), "index": i}
                                   for i, call in enumerate(message["tool_calls"])]
        chunks.append({**envelope, "choices": [{"index": index, "delta": delta,
                                               "finish_reason": None}]})
        chunks.append({**envelope, "choices": [{"index": index, "delta": {},
                                               "finish_reason": choice.get("finish_reason")}]})
    options = body.get("stream_options")
    if isinstance(options, dict) and options.get("include_usage") is True and "usage" in payload:
        chunks.append({**envelope, "choices": [], "usage": payload["usage"]})
    return b"".join(("data: " + json.dumps(chunk, ensure_ascii=False, allow_nan=False)
                     + "\n\n").encode("utf-8") for chunk in chunks) + b"data: [DONE]\n\n"


def create_private_app(session, token: str) -> FastAPI:
    """Bind one fixed session; HTTP cannot set assignments or reviewer members."""
    if not isinstance(token, str) or not token or any(c.isspace() for c in token):
        raise ValueError("a nonempty private bearer token is required")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_BearerOnly, token=token)

    @app.get("/health")
    async def health():
        return {"status": "ok", "scope": "private_intervention_session"}

    @app.post("/v1/chat/completions")
    async def complete(request: Request):
        try:
            body = await request.json()
        except (ValueError, UnicodeDecodeError):
            return _error("invalid_request", "request body must be valid JSON", 400)
        if not isinstance(body, dict):
            return _error("invalid_request", "request body must be an object", 400)
        try:
            result = await _complete_connected(session, request, body)
        except ValueError as exc:
            return _error("invalid_request", str(exc), 400)
        if result is None:
            return _error("client_disconnected", "client disconnected before completion", 499)
        payload = normalize_completion_payload(
            result.payload, allow_implicit_thinking=request_uses_thinking(body))
        headers = {key: value for key, value in result.headers.items() if key.lower() not in
                   {"content-type", "content-length", "transfer-encoding", "connection"}}
        headers["Cache-Control"] = "no-store"
        if body.get("stream") is True and 200 <= result.status_code < 300:
            return Response(_buffered_sse(payload, body), status_code=result.status_code,
                            headers=headers, media_type="text/event-stream")
        return JSONResponse(payload, status_code=result.status_code, headers=headers)

    return app


async def _finish_cleanup(awaitable):
    """Finish owned cleanup even under repeated cancellation, then propagate it."""
    task = asyncio.create_task(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


@asynccontextmanager
async def serve_private_session(session):
    """Serve on an ephemeral IPv4 loopback socket; caller owns session.aclose()."""
    import uvicorn

    class PrivateServer(uvicorn.Server):
        @contextmanager
        def capture_signals(self):
            # Embedded server must never replace the Runner's signal handlers.
            yield

    token = secrets.token_urlsafe(32)
    server = PrivateServer(uvicorn.Config(
        create_private_app(session, token), host="127.0.0.1", port=0,
        access_log=False, log_config=None, log_level="warning", lifespan="off",
        proxy_headers=False, timeout_graceful_shutdown=1))
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_task = None

    async def shutdown():
        server.should_exit = True
        if server_task is not None:
            done, _ = await asyncio.wait({server_task}, timeout=5)
            if not done:
                server_task.cancel()
            await asyncio.gather(server_task, return_exceptions=True)
        for connection in tuple(server.server_state.connections):
            connection.shutdown()
        tasks = tuple(server.server_state.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for transport in getattr(server, "servers", ()):
            transport.close()
            await transport.wait_closed()
        listener.close()

    try:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        listener.setblocking(False)
        port = listener.getsockname()[1]
        server_task = asyncio.create_task(server.serve(sockets=[listener]))
        deadline = time.monotonic() + 5
        while not server.started:
            if server_task.done():
                server_task.result()
                raise NativeHarnessError("private endpoint stopped before startup")
            if time.monotonic() >= deadline:
                raise TimeoutError("private endpoint startup timed out")
            await asyncio.sleep(0.01)
        yield {"base_url": f"http://127.0.0.1:{port}/v1", "token": token}
    finally:
        await _finish_cleanup(shutdown())


def _private_file(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "wb")


async def _stop_owned_process(process):
    # start_new_session=True makes this child's PID the owned process-group ID.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=1)
    except asyncio.TimeoutError:
        pass
    # Also reap/terminate descendants if the leader exited before its children.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


class NativeCommandDriver:
    """Capability-gated trusted command adapter, not a confinement mechanism."""

    name = "native_command_v1"
    domain = "real_harness"
    execution_kind = "environment_resume"

    def __init__(self, resume_command: list[str], *, qualification_ref: UUID,
                 validated_checkpoint_capability: bool, trusted_file_scoped_tools: bool,
                 domain: str = "real_harness"):
        if domain not in {"synthetic", "real_harness"}:
            raise NativeHarnessError("unknown native driver evidence domain")
        if (validated_checkpoint_capability is not True or trusted_file_scoped_tools is not True
                or not isinstance(qualification_ref, UUID)):
            raise NativeHarnessError("a UUID qualification and qualified trusted checkpoint driver are required")
        if (not isinstance(resume_command, list) or not resume_command
                or any(not isinstance(part, str) or not part or "\0" in part for part in resume_command)):
            raise NativeHarnessError("resume_command must be a nonempty argument list, never a shell string")
        self.resume_command = tuple(resume_command)
        self.qualification_ref = qualification_ref
        self.domain = domain

    async def resume(self, branch: dict, session, manifest) -> dict[str, Any]:
        if (manifest.protocol.domain != self.domain or manifest.harness_adapter != self.name
                or not manifest.restore_supported or not manifest.protocol.decision.native_harness_checkpoint):
            raise NativeHarnessError("manifest does not select this qualified real-harness adapter")
        if (branch.get("restored") is not True or branch.get("manifest") is None
                or branch["manifest"].snapshot_id != manifest.snapshot_id):
            raise NativeHarnessError("resume requires the matching independently restored branch")
        resources = manifest.resources
        if (resources.isolation != "trusted_local_file_tools" or not resources.declared_complete
                or not resources.quiescent or resources.background_pids or resources.external_databases
                or resources.network_services or resources.external_side_effects):
            raise NativeHarnessError("this adapter supports only qualified trusted local file tools")
        workspace, native = Path(branch["workspace"]), Path(branch["harness_state"])
        root = workspace.parent
        request_file = root / "request.json"
        if (workspace.is_symlink() or native.is_symlink() or request_file.is_symlink()
                or not workspace.is_dir() or not native.is_dir() or not request_file.is_file()
                or native.resolve() != (root / "harness_state").resolve()
                or workspace.name != "workspace"):
            raise NativeHarnessError("restored workspace, native state and request paths are required")
        audit = root / (".native-command-" + uuid4().hex)
        audit.mkdir(mode=0o700)
        (audit / "tmp").mkdir(mode=0o700)
        receipt_path = audit / "resume.json"
        with _private_file(receipt_path):
            pass
        stdout_path, stderr_path = audit / "stdout.log", audit / "stderr.log"
        process = None
        spawn = None
        with _private_file(stdout_path) as stdout, _private_file(stderr_path) as stderr:
            async with serve_private_session(session) as endpoint:
                environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "LC_CTYPE")
                               if key in os.environ}
                environment.update({
                    "HOME": str(native.resolve()),
                    "TMPDIR": str((audit / "tmp").resolve()),
                    "FUSION_MODEL_BASE_URL": endpoint["base_url"],
                    "FUSION_MODEL_API_KEY": endpoint["token"],
                    "FUSION_NATIVE_STATE": str(native.resolve()),
                    "FUSION_REQUEST_FILE": str(request_file.resolve()),
                    "FUSION_RESUME_RECEIPT": str(receipt_path.resolve()),
                })

                async def cleanup_process():
                    owned = process
                    if owned is None and spawn is not None:
                        with suppress(Exception):
                            owned = await spawn
                    if owned is not None:
                        await _stop_owned_process(owned)

                try:
                    spawn = asyncio.create_task(asyncio.create_subprocess_exec(
                        *self.resume_command, cwd=str(workspace.resolve()), env=environment,
                        stdin=asyncio.subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                        start_new_session=True))
                    process = await asyncio.shield(spawn)
                    try:
                        returncode = await asyncio.wait_for(
                            process.wait(), timeout=manifest.protocol.remaining_agent_seconds)
                    except asyncio.TimeoutError as exc:
                        raise TimeoutError("native resume deadline exhausted") from exc
                finally:
                    await _finish_cleanup(cleanup_process())
        if returncode != 0:
            raise NativeHarnessError(f"native resume command exited with status {returncode}; inspect private logs")
        info = receipt_path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 1024 * 1024:
            raise NativeHarnessError("native resume receipt must be a bounded private regular file")
        receipt_path.chmod(0o600)
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise NativeHarnessError("native resume command did not write a valid receipt") from exc
        if (not isinstance(receipt, dict) or receipt.get("snapshot_id") != str(manifest.snapshot_id)
                or type(receipt.get("external_request_index")) is not int
                or receipt["external_request_index"] != manifest.protocol.decision.external_request_index
                or any(receipt.get(key) is not True for key in
                       ("resumed_from_checkpoint", "loop_executed", "side_effects_confined"))):
            raise NativeHarnessError("native resume receipt is not bound to the registered checkpoint")
        consumed = session.receipt()
        if consumed.get("consumed") is not True or consumed.get("protocol_errors"):
            raise NativeHarnessError("native resume did not consume the registered private intervention")
        return {"harness_resumed": True, "qualification_ref": str(self.qualification_ref),
                "resume_receipt": receipt, "returncode": returncode,
                "stdout_path": str(stdout_path), "stderr_path": str(stderr_path),
                "receipt_path": str(receipt_path)}
