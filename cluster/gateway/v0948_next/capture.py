"""Archive what reaches the Gateway and what the Gateway asks the Analysts.

Capture direct, portal and bridge requests as well as Analyst round trips.
Media is content addressed. Repeated references to the same image use a
single file under media/<sha256> and a reference in each archived body.

Nothing here may affect serving: every path is wrapped and failures are swallowed.
"""

from __future__ import annotations

import base64
import binascii
from collections import deque
import hashlib
import itertools
import json
import os
import re
import sys
import threading
import time
from typing import Any
import uuid

DATA_URL = re.compile(r"data:([\w.+-]+/[\w.+-]+);base64,([A-Za-z0-9+/=]+)")
EXTENSION = {"image/png": "png", "image/jpeg": "jpg", "image/gif": "gif",
             "image/webp": "webp", "video/mp4": "mp4"}

ROOT = os.environ.get("FUSION_CAPTURE_DIR", "/work/captures/gateway")
MEDIA = os.environ.get("FUSION_CAPTURE_MEDIA_DIR", "/work/captures/media")
ENABLED = bool(ROOT)
_INSTANCE_TAG = uuid.uuid4().hex[:6]

_seq = itertools.count(1)


class _CaptureWorker:
    def __init__(self, max_items: int = 2048, max_bytes: int = 256 * 1024 * 1024):
        self.max_items = max_items
        self.max_bytes = max_bytes
        self._queue: deque[tuple[tuple, int]] = deque()
        self._ready = threading.Condition()
        self._pending = self._bytes = 0
        self._thread: threading.Thread | None = None

    def enqueue(self, task: tuple, size: int) -> bool:
        with self._ready:
            if self._pending >= self.max_items or self._bytes + size > self.max_bytes:
                return False
            if self._thread is None:
                thread = threading.Thread(target=self._run, name="gateway-capture", daemon=True)
                thread.start()
                self._thread = thread
            self._queue.append((task, size))
            self._pending += 1
            self._bytes += size
            self._ready.notify_all()
            return True

    def _run(self) -> None:
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._queue)
                task, size = self._queue.popleft()
            try:
                _write_task(task)
            except Exception:
                pass
            finally:
                del task
                with self._ready:
                    self._pending -= 1
                    self._bytes -= size
                    self._ready.notify_all()

    def flush(self, timeout: float) -> bool:
        with self._ready:
            return self._ready.wait_for(lambda: self._pending == 0, timeout)


_worker = _CaptureWorker()


def _day_dir() -> str:
    directory = os.path.join(ROOT, time.strftime("%Y-%m-%d", time.gmtime()))
    os.makedirs(directory, exist_ok=True)
    return directory


def _store_media(mime: str, payload: str) -> str:
    """Write one image or video under its own sha256 and return the digest."""
    digest = hashlib.sha256(payload.encode()).hexdigest()
    path = os.path.join(MEDIA, "%s.%s" % (digest, EXTENSION.get(mime, "bin")))
    if not os.path.exists(path):
        os.makedirs(MEDIA, exist_ok=True)
        try:
            data = base64.b64decode(payload, validate=True)
        except (ValueError, binascii.Error):
            data = payload.encode()
        tmp = path + ".part-" + uuid.uuid4().hex
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    return digest


def elide(value: Any) -> Any:
    """Copy, replacing every inline data URL with a reference to the stored original."""
    if isinstance(value, dict):
        return {key: elide(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [elide(item) for item in value]
    if isinstance(value, str):
        if "base64," not in value:
            return value
        # No size threshold on purpose: a cutoff would make the archive inconsistent,
        # with some media inline and some by reference depending on how big it happened
        # to be. Every data URL goes to the store and leaves a reference behind.

        def swap(match: "re.Match[str]") -> str:
            mime, payload = match.group(1), match.group(2)
            try:
                digest = _store_media(mime, payload)
            except OSError:
                digest = hashlib.sha256(payload.encode()).hexdigest()
            return "[media %s sha256:%s bytes:%d]" % (mime, digest, len(payload) // 4 * 3)

        return DATA_URL.sub(swap, value)
    return value


def _snapshot(value: Any, budget: int) -> tuple[Any, int]:
    """Copy mutable JSON containers and count their retained values without encoding."""
    size = 0

    def copy(item: Any) -> Any:
        nonlocal size
        size += sys.getsizeof(item)
        if size > budget:
            raise ValueError("capture exceeds byte budget")
        if isinstance(item, dict):
            return {copy(key): copy(value) for key, value in item.items()}
        if isinstance(item, (list, tuple)):
            return [copy(value) for value in item]
        return item

    snapshot = copy(value)
    return snapshot, size


def _write_task(task: tuple) -> None:
    action, *args = task
    if action == "append":
        name, payload = args
        mode, end = "a", "\n"
    else:
        if action == "caller_request":
            ts, number, meta, raw_body = args
            kind = "caller-request"
            payload = {**meta, "body": json.loads(raw_body)}
        else:
            ts, number, kind, payload = args
        tag = re.sub(r"[^A-Za-z0-9]", "", os.environ.get("FUSION_PORT", "")) or _INSTANCE_TAG
        name = f"{ts}-{tag}-{number:05d}.{kind}.json"
        mode, end = "w", ""
    body = json.dumps(elide(payload), ensure_ascii=False)
    with open(os.path.join(_day_dir(), name), mode, encoding="utf-8") as handle:
        handle.write(body + end)


def write_caller_request(meta: dict[str, Any], raw_body: bytes,
                         seq: int | None = None) -> int | None:
    """Queue the immutable original request before validation can edit its body."""
    if not ENABLED:
        return None
    number = next(_seq) if seq is None else seq
    try:
        ts = time.strftime("%H%M%S", time.gmtime())
        snapshot, size = _snapshot(dict(meta), _worker.max_bytes - len(raw_body))
        _worker.enqueue(("caller_request", ts, number, snapshot, raw_body), size + len(raw_body))
    except Exception:
        pass
    return number


def write(kind: str, payload: Any, seq: int | None = None) -> int | None:
    """Queue one capture file and return its sequence number if accepted."""
    if not ENABLED:
        return None
    try:
        number = next(_seq) if seq is None else seq
        ts = time.strftime("%H%M%S", time.gmtime())
        snapshot, size = _snapshot(payload, _worker.max_bytes - len(kind))
        if _worker.enqueue(("write", ts, number, kind, snapshot), size + len(kind)):
            return number
    except Exception:
        pass
    return None


def append(name: str, record: Any) -> None:
    """Queue one line on a shared JSONL for an Analyst round trip."""
    if not ENABLED:
        return
    try:
        snapshot, size = _snapshot(record, _worker.max_bytes - len(name))
        _worker.enqueue(("append", name, snapshot), size + len(name))
    except Exception:
        pass


def flush(timeout: float = 5.0) -> bool:
    """Wait for accepted capture tasks, including the current write, to finish."""
    return _worker.flush(timeout)
