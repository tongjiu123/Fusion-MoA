"""Reasoning-field compatibility shim between the v0.9.4.8 Gateway and D12 (vLLM 0.24).

vLLM 0.24 returns D12's thinking as `reasoning`; the Gateway (written against llama.cpp) only knows
`reasoning_content`, so every turn's thinking was dropped and the next request carried empty
`<think>\\n\\n</think>` blocks for all previous assistant turns (the chat template preserves history thinking
by default). With that history D12 produced broken code ("from datetime import date if False else None").

This shim forwards every request unchanged to D12 and, in /v1/chat/completions responses only, copies
`reasoning` to `reasoning_content` when the latter is absent: in the JSON message and in each SSE delta.
Requests are not rewritten (vLLM already accepts `reasoning_content` in history).

r2 (2026-11-13): streamed answers were lost. With thinking on, the Gateway's ThinkingStreamNormalizer holds
streamed `content` until it sees `</think>` and drops it at the end if the tag never comes; vLLM 0.24 already
separates thinking, so its content never contains the tag and every streamed answer without tools came back
empty (non-stream and tool calls were fine). For streaming requests that do not set enable_thinking=false, the
shim now prefixes the first non-empty content delta with `</think>`; the Gateway strips it and passes the answer
on unchanged.
r3 (2026-11-14): one JSON line per chat request at start and end in d12-requests.jsonl (sizes, image count,
max_tokens, stream, usage), so the requests in flight when D12 crashes can be read back.
r4 (2026-11-17): when the Gateway hangs up (its 120 s panel deadline, or the caller gave up), close the D12
connection at once. vLLM only notices a closed client when it next writes, i.e. after the whole prefill, so a
timed-out panel memo on a 500k-token context kept D12 busy for up to 15 more minutes.
r5 (2026-11-18): capture the full body of every chat request D12 receives and of its own reply, under
captures/d12-shim/<UTC date>/<HHMMSS>-<listen port>-<seq>.{request.json,response.http,meta.json}.
The router's capture only covers port 18043 and holds what the *caller* sent; by the time a request reaches D12 the Gateway has rewritten
it (panel guidance, system->user, media pruned to 8, history mechanically compacted), and the portal, the Claude
bridge and direct Gateway calls were never captured at all. response.http holds D12's own bytes, before this
shim copies reasoning -> reasoning_content and prefixes </think>. Set SHIM_CAPTURE_DIR to move it, or to the
empty string to turn capture off. Capture failures are swallowed: serving never depends on the archive.
r6 (2026-11-18): retry once with max_tokens clamped when a request misses the 1M window by a few
tokens. 74 of the 308 executor calls in the eight hours to 23:07Z were rejected 400, every one of
them over by exactly 1 token: 47 x (prompt 983,617 + max_tokens 16,384), 9 x (999,233 + 768) and
18 x (a prompt already past 1M, which clamping cannot fix and which is left to the Gateway's own
compaction). The Gateway's compaction is reactive - it reads the budget out of this very error -
so it answers by shortening the history, which changes the answer and throws away the prefix
cache. Clamping max_tokens instead keeps the prompt byte-identical. vLLM checks
prompt + max_tokens <= max_model_len before it prefills anything, so the 400 costs no GPU time
and the retry is one round trip.
r7 (2026-11-20): the r6 clamp never worked - 239 attempts over 11-18..20, 0 successes. vLLM's
"prompt contains at least N input tokens" is a lower bound, not the prompt size: for the request
behind 95 of the 97 failures on 11-20 it said 983,618 while /tokenize counts 1,252,663 (one tool
message of 1,655,468 characters). Trusting N, the clamp lowered max_tokens by 1 and retried a request
that was 252,663 tokens over. Now, on that 400, the shim asks /tokenize for the exact count (CPU only;
1.86 s for 1.25M tokens, health stayed at 6-8 ms meanwhile) and
  * prompt >= window: answers 400 at once, no second attempt, in vLLM's own wording but with the
    exact numbers, plus which message is the largest - so the caller can see what to cut;
  * prompt fits, only max_tokens overflows: lowers max_tokens to exactly what is left, retries once.
If /tokenize fails the original 400 passes through unchanged.
Usage: d12_reasoning_shim_remote.py LISTEN_PORT TARGET_PORT [TARGET_HOST]
r8 (2026-11-30): 给远端引擎用的副本。只改三件事 ——
  1. 第三个参数 TARGET_HOST，不给就是 127.0.0.1（行为和 r7 完全一致）
  2. 上游 API key 优先从 SHIM_UPSTREAM_KEY_FILE 指定的文件读，其次从 SHIM_UPSTREAM_KEY 读，加到 Authorization
     （不走命令行，命令行会进 ps）
  3. 请求日志按监听端口分文件，否则 10 个实例写同一个 d12-requests.jsonl
"""
import http.client
import itertools
import json
import os
import re
import resource
import select
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _load_upstream_auth():
    key_file = os.environ.get('SHIM_UPSTREAM_KEY_FILE', '').strip()
    if key_file:
        try:
            with open(key_file, encoding='utf-8') as handle:
                key = handle.read().strip()
        except (OSError, UnicodeError):
            raise RuntimeError('Could not read SHIM_UPSTREAM_KEY_FILE as UTF-8') from None
        if not key:
            raise RuntimeError('SHIM_UPSTREAM_KEY_FILE is empty')
    else:
        key = os.environ.get('SHIM_UPSTREAM_KEY', '').strip()
    return key, {'Authorization': 'Bearer ' + key} if key else {}


LISTEN = TARGET = None
TARGET_HOST = '127.0.0.1'
UPSTREAM_KEY, UPSTREAM_AUTH = _load_upstream_auth()
REQUEST_LOG = None
LOG_LOCK = threading.Lock()
SEQ = itertools.count(1)
CALLER_READ_TIMEOUT = 180.0
MAX_REQUEST_BYTES = int(os.environ.get('SHIM_MAX_REQUEST_BYTES', str(200 * 1024 * 1024)))
MAX_CHUNK_LINE_BYTES = 8192
MAX_CHUNK_TRAILERS = 64

# r5: full bodies of what D12 actually received and returned. The backup router already
# captures what callers send to 18043, but by the time a request reaches D12 the Gateway
# has rewritten it - panel guidance merged into the system message, a mid-conversation
# system message turned into user, media pruned to the newest 8 attachments, history
# mechanically compacted when it overflowed 1M. None of that was recoverable from the
# router capture, and the portal, the Claude bridge and direct Gateway calls were not
# captured at all. The Gateway's D12_BASE_URL is this shim, so this is the one choke
# point that sees every executor call whatever entry the caller used.
# Capture must never affect serving: every write is wrapped and failures are ignored.
CAPTURE_DIR = os.environ.get('SHIM_CAPTURE_DIR', 'captures/d12-shim')
CAPTURE_RESPONSE_MAX_BYTES = 64 * 1024 * 1024


def raise_nofile_limit(target=65535):
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        desired = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft != resource.RLIM_INFINITY and soft < desired:
            resource.setrlimit(resource.RLIMIT_NOFILE, (desired, hard))
    except (OSError, ValueError):
        pass


def _set_socket_option(sock, level, option, value):
    if option is not None:
        try:
            sock.setsockopt(level, option, value)
        except OSError:
            pass


def log_request(**fields):
    fields['t'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    with LOG_LOCK:
        if REQUEST_LOG is not None:
            REQUEST_LOG.write(json.dumps(fields, ensure_ascii=False) + '\n')
            REQUEST_LOG.flush()


def capture_base(seq, started):
    """One name prefix per request, fixed at arrival.

    The request body is written when the request arrives and the reply when it ends,
    which for a long generation is minutes apart - so the prefix has to come from the
    arrival time, not from each write, or the three files of one request end up under
    different names.
    """
    if not CAPTURE_DIR:
        return None
    try:
        now = time.gmtime(started)
        directory = os.path.join(CAPTURE_DIR, time.strftime('%Y-%m-%d', now))
        stamp = time.strftime('%H%M%S', now)
        stem = f'{stamp}-{LISTEN}-{seq:05d}' if LISTEN else f'{stamp}-{seq:05d}'
        return os.path.join(directory, stem)
    except Exception:
        return None


class _ShimCaptureWriter:
    def __init__(self, max_items=2048, max_bytes=256 * 1024 * 1024):
        self.max_items = max_items
        self.max_bytes = max_bytes
        self.condition = threading.Condition()
        self.queue = deque()
        self.pending = self.pending_bytes = 0
        self.thread = None

    def enqueue(self, base, suffix, data, size):
        with self.condition:
            if self.pending >= self.max_items or self.pending_bytes + size > self.max_bytes:
                return
            if self.thread is None:
                thread = threading.Thread(target=self._run, name='shim-capture', daemon=True)
                thread.start()
                self.thread = thread
            self.queue.append((base, suffix, data, size))
            self.pending += 1
            self.pending_bytes += size
            self.condition.notify_all()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.queue)
                base, suffix, data, size = self.queue.popleft()
            try:
                os.makedirs(os.path.dirname(base) or '.', exist_ok=True)
                with open('%s.%s' % (base, suffix), 'wb') as handle:
                    if isinstance(data, list):
                        handle.writelines(data)
                    else:
                        handle.write(data)
            except Exception:
                pass
            finally:
                del data
                with self.condition:
                    self.pending -= 1
                    self.pending_bytes -= size
                    self.condition.notify_all()

    def flush(self, timeout):
        with self.condition:
            return self.condition.wait_for(lambda: not self.pending, timeout)


_capture_writer = _ShimCaptureWriter()


def capture(base, suffix, data):
    """Queue one capture file. A list of response buffers transfers to the worker."""
    if base:
        try:
            if isinstance(data, str):
                data = data.encode('utf-8')
            size = sum(len(part) for part in data) if isinstance(data, list) else len(data)
            _capture_writer.enqueue(base, suffix, data, size)
        except Exception:
            pass


def flush_captures(timeout=5.0):
    return _capture_writer.flush(timeout)


_UNPARSED = object()


def _parse_request(body):
    try:
        return json.loads(body)
    except ValueError:
        return None


def request_features(body, parsed=_UNPARSED):
    req = _parse_request(body) if parsed is _UNPARSED else parsed
    if not isinstance(req, dict):
        return {'bytes': len(body)}
    messages = req.get('messages') or []
    media = sum(1 for m in messages if isinstance(m, dict) and isinstance(m.get('content'), list)
                for part in m['content'] if isinstance(part, dict) and part.get('type') in ('image_url', 'video_url'))
    kwargs = req.get('chat_template_kwargs') or {}
    return {'bytes': len(body), 'messages': len(messages), 'media': media, 'tools': len(req.get('tools') or []),
            'max_tokens': req.get('max_tokens'), 'stream': bool(req.get('stream')),
            'thinking': kwargs.get('enable_thinking'), 'effort': kwargs.get('reasoning_effort')}


HOP = {'connection', 'keep-alive', 'transfer-encoding', 'content-length', 'host'}
CHUNK_SIZE = re.compile(rb'[0-9A-Fa-f]+')

# vLLM's own wording, which carries all three numbers needed to repair the request:
# "This model's maximum context length is 1000000 tokens. However, you requested 16384 output
#  tokens and your prompt contains at least 983617 input tokens, for a total of at least 1000001
#  tokens. Please reduce ..."
CONTEXT_LIMIT = re.compile(
    r"maximum context length is (\d+) tokens.*?"
    r"requested (\d+) output tokens.*?"
    r"prompt contains at least (\d+) input tokens",
    re.S)
OUTPUT_KEYS = ('max_tokens', 'max_completion_tokens')


TOKENIZE_TIMEOUT = 60


def true_prompt_tokens(request):
    """The engine's exact prompt count from /tokenize (CPU only), or None on any failure."""
    probe = {'model': request.get('model'), 'messages': request['messages']}
    for key in ('tools', 'chat_template_kwargs'):
        if request.get(key):
            probe[key] = request[key]
    conn = None
    try:
        conn = http.client.HTTPConnection(TARGET_HOST, TARGET, timeout=TOKENIZE_TIMEOUT)
        conn.request('POST', '/tokenize', body=json.dumps(probe, ensure_ascii=False).encode(),
                     headers={'Content-Type': 'application/json', **UPSTREAM_AUTH})
        reply = conn.getresponse()
        if reply.status != 200:
            return None
        count = json.loads(reply.read()).get('count')
        return count if isinstance(count, int) else None
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        return None
    finally:
        if conn is not None:
            conn.close()


def largest_message(messages):
    """(index, role, characters of text) of the biggest message, for the error text."""
    best = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        content = message.get('content')
        if isinstance(content, str):
            size = len(content)
        elif isinstance(content, list):
            size = sum(len(part.get('text') or '') for part in content if isinstance(part, dict))
        else:
            size = 0
        if best is None or size > best[2]:
            best = (index, message.get('role'), size)
    return best


def context_overflow(body, error_bytes, parsed=_UNPARSED):
    """Decide what to do with a 400 that missed the context window.

    Returns None - pass the 400 through unchanged - or (action, payload, info):
      'reject'  the prompt alone fills the window: payload is the 400 to send at once, in vLLM's
                own wording (anything parsing it keeps working) but with the exact count;
      'clamp'   the prompt fits: payload is the body with overflowing output limits lowered
                to exactly what is left, to be sent once more.
    """
    found = CONTEXT_LIMIT.search(error_bytes.decode('utf-8', 'replace'))
    if not found:
        return None
    limit, requested, quoted = (int(group) for group in found.groups())
    request = _parse_request(body) if parsed is _UNPARSED else parsed
    if not isinstance(request, dict) or not isinstance(request.get('messages'), list):
        return None
    prompt = true_prompt_tokens(request)
    if prompt is None:
        return None
    info = {'prompt_tokens': prompt, 'vllm_quoted': quoted, 'limit': limit, 'max_tokens': requested}
    if prompt >= limit:
        message = (
            f"This model's maximum context length is {limit} tokens. However, you requested "
            f"{requested} output tokens and your prompt contains at least {prompt} input tokens, "
            f"for a total of at least {prompt + requested} tokens. Please reduce the length of the "
            f"input prompt or the number of requested output tokens. "
            f"(parameter=input_tokens, value={prompt}) "
            f"The prompt alone is {prompt - limit} tokens over the window, so no output budget can "
            f"make it fit.")
        biggest = largest_message(request['messages'])
        if biggest:
            message += (f" Largest message: messages[{biggest[0]}] role={biggest[1]}, "
                        f"{biggest[2]} characters.")
        reply = {'error': {'message': message, 'type': 'BadRequestError',
                           'param': 'input_tokens', 'code': 400}}
        return 'reject', json.dumps(reply, ensure_ascii=False).encode(), info
    allowed = limit - prompt
    budgets = {key: request[key] for key in OUTPUT_KEYS
               if type(request.get(key)) is int and request[key] > allowed}
    if not budgets:
        return None
    field = next((key for key, budget in budgets.items() if budget == requested),
                 next(iter(budgets)))
    for key in budgets:
        request[key] = allowed
    thinking_limit = max(1, allowed // 2)
    for container in (request, request.get('chat_template_kwargs')):
        if isinstance(container, dict):
            budget = container.get('thinking_token_budget')
            if isinstance(budget, int) and not isinstance(budget, bool) and budget > 0:
                container['thinking_token_budget'] = min(budget, thinking_limit)
    info.update(field=field, from_tokens=budgets[field], to=allowed)
    return 'clamp', json.dumps(request, ensure_ascii=False).encode(), info


def add_reasoning_content(container):
    if isinstance(container, dict) and container.get('reasoning') and not container.get('reasoning_content'):
        container['reasoning_content'] = container['reasoning']


_THINK_OFF_EFFORTS = {'none', 'off', 'false', '0'}
_QWEN4_EFFORT_MAP = {
    'minimal': 'low',
    'low': 'low',
    'medium': 'low',
    'high': 'high',
    'xhigh': 'xhigh',
    'max': 'high',
}
SHIM_THINKING_BUDGET_LOW = int(os.environ.get('SHIM_THINKING_BUDGET_LOW', '2048'))
SHIM_THINKING_BUDGET_HIGH = int(os.environ.get('SHIM_THINKING_BUDGET_HIGH', '8192'))


def sanitize_thinking_conflict(body, parsed=_UNPARSED, is_tokenize=False):
    """Normalize thinking & reasoning_effort for Qwen4Exp vLLM 0.32 and enforce hard
    thinking_token_budget cap so no request can spend >2048 tokens (low) or >8192 (high)
    in runaway thinking, while eliminating all 400 Conflicting/Unexpected effort errors."""
    req = _parse_request(body) if parsed is _UNPARSED else parsed
    if not isinstance(req, dict):
        return body, req
    model_l = str(req.get('model') or '').lower()
    is_qwen4 = 'qwen4' in model_l
    ctk = req.get('chat_template_kwargs')
    ctk_dict = ctk if isinstance(ctk, dict) else {}
    top_eff = req.get('reasoning_effort')
    ctk_eff = ctk_dict.get('reasoning_effort')
    top_eff_l = top_eff.strip().lower() if isinstance(top_eff, str) else ''
    ctk_eff_l = ctk_eff.strip().lower() if isinstance(ctk_eff, str) else ''

    # 1. Explicit thinking OFF: strip conflicting reasoning_effort & thinking_token_budget
    #    Note: enable_thinking=True paired with reasoning_effort=off is normalized to ON(low) below.
    explicit_on = ctk_dict.get('enable_thinking') is True
    top_off = req.get('enable_thinking') is False
    think_off = (
        ctk_dict.get('enable_thinking') is False
        or top_off
        or (not explicit_on and (top_eff_l in _THINK_OFF_EFFORTS or ctk_eff_l in _THINK_OFF_EFFORTS))
    )
    if think_off:
        needs = (
            ctk_dict.get('enable_thinking') is not False
            or 'enable_thinking' in req
            or 'reasoning_effort' in req
            or 'reasoning_effort' in ctk_dict
            or 'thinking_token_budget' in req
            or 'thinking_token_budget' in ctk_dict
        )
        if not needs:
            return body, req
        updated = dict(req)
        new_ctk = dict(ctk_dict)
        new_ctk['enable_thinking'] = False
        new_ctk.pop('reasoning_effort', None)
        new_ctk.pop('thinking_token_budget', None)
        updated['chat_template_kwargs'] = new_ctk
        updated.pop('enable_thinking', None)
        updated.pop('reasoning_effort', None)
        updated.pop('thinking_token_budget', None)
        return json.dumps(updated, ensure_ascii=False).encode('utf-8'), updated

    if not is_qwen4:
        # Protect legacy 27B vLLM 0.28 from unknown thinking_token_budget field
        if 'thinking_token_budget' in req:
            updated = dict(req)
            updated.pop('thinking_token_budget', None)
            return json.dumps(updated, ensure_ascii=False).encode('utf-8'), updated
        return body, req

    # 2. Qwen4 with thinking ON (or default): normalize unsupported efforts & enforce hard budget
    updated = dict(req)
    new_ctk = dict(ctk_dict)
    changed = False

    raw_eff = top_eff_l or ctk_eff_l
    if raw_eff in _THINK_OFF_EFFORTS or not raw_eff:
        norm_eff = 'low'
    else:
        norm_eff = _QWEN4_EFFORT_MAP.get(raw_eff, 'low')

    if updated.get('reasoning_effort') != norm_eff:
        updated['reasoning_effort'] = norm_eff
        changed = True
    if new_ctk.get('reasoning_effort') != norm_eff:
        new_ctk['reasoning_effort'] = norm_eff
        updated['chat_template_kwargs'] = new_ctk
        changed = True

    if is_tokenize:
        if 'thinking_token_budget' in updated:
            updated.pop('thinking_token_budget', None)
            changed = True
    else:
        cap = SHIM_THINKING_BUDGET_LOW if norm_eff == 'low' else SHIM_THINKING_BUDGET_HIGH
        if cap > 0:
            for mk in ('max_tokens', 'max_completion_tokens'):
                mv = updated.get(mk)
                if type(mv) is int and mv > 0:
                    cap = min(cap, max(1, mv // 2))
                    break
            cur_tb = updated.get('thinking_token_budget')
            if not (type(cur_tb) is int and 0 < cur_tb <= cap):
                updated['thinking_token_budget'] = cap
                changed = True

    if not changed:
        return body, req
    return json.dumps(updated, ensure_ascii=False).encode('utf-8'), updated


class _RelayResponse(http.client.HTTPResponse):
    def _peek_chunked(self, n):
        # The default peek() turns a missing chunk header into a clean-looking EOF.
        # Let IncompleteRead reach the SSE relay, including for an empty response.
        remaining = self._get_chunk_left()
        return b'' if remaining is None else self.fp.peek(remaining)[:remaining]


class RequestBodyError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class Shim(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def setup(self):
        super().setup()
        sock = self.connection
        _set_socket_option(sock, socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        _set_socket_option(sock, socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        # macOS calls TCP_KEEPIDLE TCP_KEEPALIVE.
        idle = getattr(socket, 'TCP_KEEPIDLE', getattr(socket, 'TCP_KEEPALIVE', None))
        _set_socket_option(sock, socket.IPPROTO_TCP, idle, 60)
        _set_socket_option(sock, socket.IPPROTO_TCP, getattr(socket, 'TCP_KEEPINTVL', None), 15)
        _set_socket_option(sock, socket.IPPROTO_TCP, getattr(socket, 'TCP_KEEPCNT', None), 4)
        sock.settimeout(CALLER_READ_TIMEOUT)

    def log_message(self, fmt, *args):
        pass

    def handle_one_request(self):
        try:
            self.connection.settimeout(CALLER_READ_TIMEOUT)
        except OSError:
            pass
        try:
            super().handle_one_request()
        except ConnectionResetError:
            if not getattr(self, 'delivered', False):
                raise
            # The socket can report a reset on the next read after a successful flush.
            self.close_connection = True

    def watch_caller(self, conn, done, upstream_socket=None):
        sock = self.connection
        if upstream_socket is None:
            upstream_socket = conn.sock
        try:
            poller = None
            if hasattr(select, 'poll'):
                fd = sock.fileno()
                if fd < 0:
                    raise ValueError('closed caller socket')
                poller = select.poll()
                poller.register(fd, select.POLLIN)
            while not done.is_set():
                if poller is None:
                    readable, _, _ = select.select([sock], [], [], 1.0)
                    if not readable:
                        continue
                else:
                    events = poller.poll(1000)
                    if not events:
                        continue
                    _, mask = events[0]
                    if mask & (select.POLLERR | select.POLLNVAL) or not mask & select.POLLIN:
                        break
                if done.is_set() or sock.recv(1, socket.MSG_PEEK):
                    return            # more bytes from the Gateway; nothing to judge by
                break
        except (OSError, ValueError):
            pass
        if not done.is_set():
            self.caller_gone = True
            try:
                upstream_socket.shutdown(socket.SHUT_RDWR)
            except (OSError, AttributeError):
                pass

    def _read_chunked_body(self):
        body = bytearray()
        while True:
            line = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
            size_field = line[:-2].split(b';', 1)[0]
            if (len(line) > MAX_CHUNK_LINE_BYTES or not line.endswith(b'\r\n')
                    or CHUNK_SIZE.fullmatch(size_field) is None):
                raise RequestBodyError(400, 'Invalid chunk size')
            size = int(size_field, 16)
            if size == 0:
                break
            if size > MAX_REQUEST_BYTES - len(body):
                raise RequestBodyError(413, 'Request body too large')
            chunk = self.rfile.read(size)
            if len(chunk) != size or self.rfile.readline(2) != b'\r\n':
                raise RequestBodyError(400, 'Invalid chunk data or terminator')
            body.extend(chunk)

        for _ in range(MAX_CHUNK_TRAILERS + 1):
            trailer = self.rfile.readline(MAX_CHUNK_LINE_BYTES + 1)
            if trailer == b'\r\n':
                return body
            if len(trailer) > MAX_CHUNK_LINE_BYTES or not trailer.endswith(b'\r\n'):
                raise RequestBodyError(400, 'Invalid chunk trailer')
        raise RequestBodyError(400, 'Too many chunk trailers')

    def _read_request_body(self):
        encodings = [token.strip().lower()
                     for header in self.headers.get_all('Transfer-Encoding', ())
                     for token in header.split(',')]
        if encodings:
            if encodings != ['chunked']:
                raise RequestBodyError(400, 'Unsupported Transfer-Encoding')
            return self._read_chunked_body()

        lengths = self.headers.get_all('Content-Length', ())
        if not lengths:
            return None
        value = lengths[0].strip(' \t')
        if len(lengths) != 1 or re.fullmatch(r'[0-9]+', value) is None:
            raise RequestBodyError(400, 'Invalid Content-Length')
        try:
            length = int(value)
        except ValueError:
            raise RequestBodyError(400, 'Invalid Content-Length') from None
        if length > MAX_REQUEST_BYTES:
            raise RequestBodyError(413, 'Request body too large')
        if not length:
            return None
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestBodyError(400, 'Incomplete request body')
        return body

    def forward(self):
        started = time.time()   # before the upstream call, so total_seconds is the whole request
        try:
            body = self._read_request_body()
        except RequestBodyError as exc:
            self.close_connection = True
            try:
                self.send_error(exc.status, str(exc))
            except OSError:
                pass
            return
        except OSError:
            self.close_connection = True
            return
        self.connection.settimeout(None)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        if UPSTREAM_AUTH:
            headers = {k: v for k, v in headers.items() if k.lower() != 'authorization'}
            headers.update(UPSTREAM_AUTH)
        rewrite = self.path.split('?')[0].endswith('/chat/completions')
        parsed_body = _UNPARSED
        self.caller_gone = False
        self.delivered = False
        self.truncated = False
        self.clamped = None
        self.overflow = None
        done = threading.Event()

        def send(payload):
            """One upstream attempt, with its own connection and its own caller watcher."""
            connection = http.client.HTTPConnection(TARGET_HOST, TARGET, timeout=7200)
            connection.response_class = _RelayResponse
            try:
                connection.connect()
                upstream_socket = connection.sock
                _set_socket_option(upstream_socket, socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                threading.Thread(target=self.watch_caller, args=(connection, done, upstream_socket),
                                 daemon=True).start()
                connection.request(self.command, self.path, body=payload, headers=headers)
                return connection, connection.getresponse()
            except BaseException:
                done.set()
                connection.close()
                raise

        conn = response = None
        prefetched = None
        is_tok = self.path.split('?')[0].endswith('/tokenize')
        if body and (rewrite or is_tok):
            body, parsed_body = sanitize_thinking_conflict(body, parsed_body, is_tokenize=is_tok)
        try:
            conn, response = send(body)
            if rewrite and body and parsed_body is _UNPARSED:
                parsed_body = _parse_request(body)
            if rewrite and body and response.status == 400 and not self.caller_gone:
                # Looking at the error consumes the reply, so it has to be carried on to
                # relay(): when the clamp declines - the prompt alone already fills the
                # window - these bytes are still the answer the Gateway must receive, and
                # re-reading a drained response would send it a 400 with no body and the
                # original Content-Length, which it sees as a dropped connection.
                prefetched = self._read_upstream_body(response)
                if prefetched is not None:
                    verdict = context_overflow(body, prefetched, parsed=parsed_body)
                    if verdict is not None:
                        action, payload, info = verdict
                        self.overflow = dict(info, action=action)
                        if action == 'reject':
                            prefetched = payload      # over the window: answer now, no second attempt
                        else:
                            done.set()
                            response.close()
                            conn.close()
                            if self.caller_gone:
                                # Keep the logged features aligned with the body actually sent.
                                parsed_body = _parse_request(body)
                            else:
                                self.clamped = {'field': info['field'], 'from': info['from_tokens'],
                                                'to': info['to']}
                                body = payload
                                done = threading.Event()
                                conn, response = send(body)
                                prefetched = None
        except (OSError, http.client.HTTPException) as exc:
            done.set()
            if response is not None:
                response.close()
            if conn is not None:
                conn.close()
            self.close_connection = True
            status = 499 if self.caller_gone else self._send_upstream_unavailable(exc, done)
            if rewrite and body:
                try:
                    features = request_features(body, parsed=parsed_body)
                except (AttributeError, TypeError):
                    # Malformed chat fields may prevent feature extraction.
                    features = {'bytes': len(body)}
                seq = next(SEQ)
                log_request(event='start', seq=seq, **features)
                final_status = 499 if self.caller_gone and not self.delivered else status
                note = 'gateway_gone' if final_status == 499 else 'upstream_unavailable'
                log_request(event='end', seq=seq, status=final_status, usage=None, note=note)
            return
        seq = next(SEQ) if rewrite and body else None
        base = capture_base(seq, started) if seq is not None else None
        self.captured = [] if base else None
        self.last_usage = None
        self.captured_bytes = 0
        features = None
        status = response.status
        try:
            if seq is not None:
                features = request_features(body, parsed=parsed_body)
                log_request(event='start', seq=seq, **features)
                capture(base, 'request.json', body)
            if self.truncated:
                status = self._send_truncated_response(done)
            elif not self.caller_gone:
                status = (self.relay(response, rewrite, body, prefetched,
                                     parsed_body=parsed_body, done=done) or status)
        except (OSError, http.client.HTTPException):
            if not self.caller_gone and not self.delivered:
                raise
        finally:
            done.set()
            response.close()
            conn.close()
            if features is not None:
                caller_gone = self.caller_gone and not self.delivered
                status = 499 if caller_gone else status
                failure = {'truncated': True, 'note': 'upstream_truncated'} if self.truncated else {}
                log_request(event='end', seq=seq, status=status, usage=self.last_usage,
                            clamped=self.clamped, overflow=self.overflow, **failure)
                if base:
                    capture(base, 'response.http', self.captured)
                    self.captured = None
                    capture(base, 'meta.json', json.dumps({
                        'seq': seq,
                        'received': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started)),
                        'path': self.path,
                        'status': status,
                        'caller_gone': caller_gone,
                        # request.max_tokens below is what D12 finally saw, not what was asked.
                        'clamped': self.clamped,
                        'overflow': self.overflow,
                        'usage': self.last_usage,
                        'request': features,
                        'response_bytes': self.captured_bytes,
                        'content_type': response.headers.get('Content-Type', ''),
                        'total_seconds': round(time.time() - started, 3),
                        **failure,
                    }, ensure_ascii=False, indent=1))

    def _capture_response(self, raw):
        if self.captured is None or self.capture_response_full:
            return
        if self.captured_bytes + len(raw) > CAPTURE_RESPONSE_MAX_BYTES:
            self.capture_response_full = True
            return
        self.captured_bytes += len(raw)
        # Group small lines to bound the overhead of retaining one object per line.
        if len(raw) >= 65536:
            self.captured.append(raw)
        elif (self.captured and isinstance(self.captured[-1], bytearray)
              and len(self.captured[-1]) + len(raw) <= 65536):
            self.captured[-1].extend(raw)
        else:
            self.captured.append(bytearray(raw))

    def _read_upstream_body(self, response):
        try:
            return response.read()
        except (OSError, http.client.HTTPException):
            self.close_connection = True
            if not self.caller_gone:
                self.truncated = True
            return None

    def _send_truncated_response(self, done):
        if not self.caller_gone:
            try:
                self.send_error(502, 'Upstream response truncated')
            except OSError:
                self.caller_gone = True
            else:
                self.delivered = True
                if done is not None:
                    done.set()
        return 502

    def _send_upstream_unavailable(self, exc, done):
        self.close_connection = True
        if not self.caller_gone:
            # HTTP protocol errors can contain raw upstream text, including echoed headers.
            message = str(exc) if isinstance(exc, OSError) else ''
            detail = f'{type(exc).__name__}: {message}' if message else type(exc).__name__
            payload = json.dumps({
                'error': {
                    'type': 'upstream_unavailable',
                    'message': f'Upstream engine unavailable ({detail[:200]})',
                }
            }, ensure_ascii=False).encode('utf-8')
            try:
                self.send_response(502, 'Bad Gateway')
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
            except OSError:
                self.caller_gone = True
            else:
                self.delivered = True
                if done is not None:
                    done.set()
        return 502

    def relay(self, response, rewrite, body, prefetched=None, parsed_body=_UNPARSED, done=None):
        """prefetched holds the reply bytes when forward() already read them to decide
        whether the output budget could be clamped. A prefetched reply is always the
        400 error object, never a stream, so it takes the plain-body path below."""
        self.delivered = False
        if not hasattr(self, 'caller_gone'):
            self.caller_gone = False

        def mark_delivered():
            self.delivered = True
            if done is not None:
                done.set()

        self.last_usage = None
        if not hasattr(self, 'captured'):
            self.captured = None
        self.captured_bytes = 0
        self.capture_response_full = False
        close_thinking = False
        if rewrite and body:
            request = _parse_request(body) if parsed_body is _UNPARSED else parsed_body
            if isinstance(request, dict):
                kwargs = request.get('chat_template_kwargs') or {}
                if isinstance(kwargs, dict):
                    close_thinking = kwargs.get('enable_thinking') is not False
        content_type = response.headers.get('Content-Type', '')
        if prefetched is None and rewrite and content_type.startswith('text/event-stream'):
            stream_complete = False
            writing_to_caller = True
            try:
                self.send_response(response.status)
                for key, value in response.headers.items():
                    if key.lower() not in HOP:
                        self.send_header(key, value)
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                writing_to_caller = False
                for raw in response:
                    if self.caller_gone:
                        break
                    self._capture_response(raw)   # D12's own bytes, before the rewrite
                    line = raw
                    if raw.startswith(b'data: {'):
                        try:
                            event = json.loads(raw[6:])
                        except ValueError:
                            pass
                        else:
                            if event.get('usage'):
                                self.last_usage = event['usage']
                            for choice in event.get('choices') or []:
                                delta = choice.get('delta')
                                add_reasoning_content(delta)
                                if (close_thinking and isinstance(delta, dict)
                                        and isinstance(delta.get('content'), str) and delta['content']):
                                    delta['content'] = '</think>' + delta['content']
                                    close_thinking = False
                            line = b'data: ' + json.dumps(event).encode() + b'\n'
                    writing_to_caller = True
                    self.wfile.write(b'%x\r\n%s\r\n' % (len(line), line))
                    self.wfile.flush()
                    writing_to_caller = False
                    if raw.startswith(b'data:') and raw[5:].strip() == b'[DONE]':
                        # The caller may close after [DONE]. Keep relaying the event separator.
                        mark_delivered()
                else:
                    # readline() can silently reach EOF with bytes still outstanding.
                    incomplete = isinstance(response, http.client.HTTPResponse) and (
                        response.length or (response.chunked and response.chunk_left is not None)
                    )
                    if not self.caller_gone and not incomplete:
                        writing_to_caller = True
                        self.wfile.write(b'0\r\n\r\n')
                        self.wfile.flush()
                        stream_complete = True
                        mark_delivered()
                    elif incomplete and not self.caller_gone and not self.delivered:
                        self.truncated = True
            except (OSError, http.client.HTTPException):
                # Closing without a final chunk is how the caller sees an interrupted reply.
                if not self.delivered:
                    if writing_to_caller:
                        # A write may fail before the watcher observes the disconnect.
                        self.caller_gone = True
                    elif not self.caller_gone:
                        self.truncated = True
            finally:
                if not stream_complete:
                    self.close_connection = True
            return
        data = self._read_upstream_body(response) if prefetched is None else prefetched
        if data is None:
            if self.truncated:
                return self._send_truncated_response(done)
            return
        self._capture_response(data)          # D12's own bytes, before the rewrite below
        if rewrite and data and content_type.startswith('application/json'):
            try:
                payload = json.loads(data)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                self.last_usage = payload.get('usage')
                for choice in payload.get('choices') or []:
                    add_reasoning_content(choice.get('message'))
                data = json.dumps(payload).encode()
        if self.caller_gone:
            self.close_connection = True
            return
        try:
            self.send_response(response.status)
            for key, value in response.headers.items():
                if key.lower() not in HOP:
                    self.send_header(key, value)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.wfile.flush()
        except (OSError, http.client.HTTPException):
            self.caller_gone = True
            self.close_connection = True
            return
        mark_delivered()

    do_GET = do_POST = forward


class ShimServer(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True
    allow_reuse_address = True


def main():
    global LISTEN, TARGET, TARGET_HOST, REQUEST_LOG, UPSTREAM_KEY, UPSTREAM_AUTH
    if not UPSTREAM_AUTH and os.environ.get('SHIM_UPSTREAM_KEY_FILE', '').strip():
        UPSTREAM_KEY, UPSTREAM_AUTH = _load_upstream_auth()
    raise_nofile_limit(65535)
    LISTEN, TARGET = int(sys.argv[1]), int(sys.argv[2])
    TARGET_HOST = sys.argv[3] if len(sys.argv) > 3 else '127.0.0.1'
    with open('d12-requests-%d.jsonl' % LISTEN, 'a', encoding='utf-8') as request_log:
        REQUEST_LOG = request_log
        print(f'reasoning shim 127.0.0.1:{LISTEN} -> {TARGET_HOST}:{TARGET}'
              f"  key={'yes' if UPSTREAM_KEY else 'no'}", flush=True)
        try:
            with ShimServer(('127.0.0.1', LISTEN), Shim) as server:
                server.serve_forever()
        finally:
            flush_captures()
            with LOG_LOCK:
                REQUEST_LOG = None


if __name__ == '__main__':
    main()
