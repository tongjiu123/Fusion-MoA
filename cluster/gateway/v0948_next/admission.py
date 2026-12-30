"""ASGI admission: maintenance drain plus a bounded active/queued request cap."""

import asyncio
import os
from collections import deque
from pathlib import Path

from starlette.responses import JSONResponse


MAX_REQUEST_BYTES = int(os.environ.get("FUSION_MAX_REQUEST_BYTES", str(200 * 1024 * 1024)))


class Admission:
    def __init__(self):
        self.active_requests = 0
        self.queued_requests = 0
        # 0 means unlimited (the old behaviour).
        self.max_active = int(os.environ.get("FUSION_MAX_ACTIVE_REQUESTS", "0"))
        self.max_queued = int(os.environ.get("FUSION_MAX_QUEUED_REQUESTS", "0"))
        self.slots = asyncio.Semaphore(self.max_active) if self.max_active > 0 else None
        # How long a request may wait for a slot before it gets a 504; 0 = no limit.
        self.queue_timeout = float(os.environ.get("FUSION_QUEUE_TIMEOUT_SECONDS", "0"))

    @property
    def maintenance(self):
        marker = os.environ.get("FUSION_MAINTENANCE_FILE")
        return bool(marker and Path(marker).exists())

    def snapshot(self):
        return {"active_requests": self.active_requests, "queued_requests": self.queued_requests,
                "max_active_requests": self.max_active, "max_queued_requests": self.max_queued,
                "queue_timeout_seconds": self.queue_timeout}


def _reject(status, error_type, message):
    return JSONResponse({"error": {"type": error_type, "message": message}},
                        status_code=status, headers={"Retry-After": "30"})


def request_too_large():
    return JSONResponse({"error": {
        "message": "request body exceeds maximum allowed size",
        "type": "invalid_request_error",
        "code": "request_too_large",
    }}, status_code=413)


async def _wait_for_disconnect(receive, buffered):
    buffered_bytes = 0
    while True:
        message = await receive()
        if message.get("type") == "http.disconnect":
            return 499
        buffered_bytes += len(message.get("body", b""))
        if buffered_bytes > MAX_REQUEST_BYTES:
            buffered.clear()
            return 413
        buffered.append(message)


class InferenceAdmissionMiddleware:
    def __init__(self, app, admission):
        self.app = app
        self.admission = admission

    async def __call__(self, scope, receive, send):
        inference = (scope["type"] == "http" and scope.get("method") == "POST"
                     and scope.get("path") == "/v1/chat/completions")
        if not inference:
            return await self.app(scope, receive, send)
        admission = self.admission
        if admission.maintenance:
            return await _reject(503, "maintenance", "service is temporarily draining; retry later")(
                scope, receive, send)
        slots = admission.slots
        acquired = False
        app_receive = receive
        if slots is not None:
            if (admission.max_queued > 0 and slots.locked()
                    and admission.queued_requests >= admission.max_queued):
                return await _reject(429, "rate_limit_exceeded", "server busy: request queue is full; retry later")(
                    scope, receive, send)
            if not slots.locked() and admission.queued_requests == 0:
                await slots.acquire()
                acquired = True
            else:
                buffered = deque()
                admission.queued_requests += 1
                acquire_task = asyncio.create_task(slots.acquire())
                disconnect_task = asyncio.create_task(_wait_for_disconnect(receive, buffered))
                timeout = admission.queue_timeout if admission.queue_timeout > 0 else None
                try:
                    try:
                        await asyncio.wait({acquire_task, disconnect_task}, timeout=timeout,
                                           return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        acquire_task.cancel()
                        disconnect_task.cancel()
                        await asyncio.gather(acquire_task, disconnect_task, return_exceptions=True)

                    # A rejection wins even if the slot becomes available on the same turn.
                    rejection = None if disconnect_task.cancelled() else disconnect_task.result()
                    if rejection is None and not acquire_task.cancelled():
                        acquire_task.result()
                        acquired = True
                finally:
                    admission.queued_requests -= 1
                    if (not acquired and acquire_task.done() and not acquire_task.cancelled()
                            and acquire_task.exception() is None):
                        slots.release()

                if rejection == 413:
                    return await request_too_large()(scope, receive, send)
                if rejection == 499:
                    buffered.clear()
                    try:
                        await _reject(499, "client_disconnected", "client disconnected while queued")(
                            scope, receive, send)
                    except Exception:
                        pass
                    return
                if not acquired:
                    buffered.clear()
                    return await _reject(504, "queue_timeout",
                                         "waited %d s in the queue without a free slot; retry later"
                                         % admission.queue_timeout)(scope, receive, send)
                if buffered:
                    async def replay_receive():
                        if buffered:
                            return buffered.popleft()
                        return await receive()

                    app_receive = replay_receive
        admission.active_requests += 1
        try:
            await self.app(scope, app_receive, send)
        finally:
            admission.active_requests -= 1
            if acquired:
                slots.release()
