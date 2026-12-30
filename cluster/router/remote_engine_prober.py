#!/usr/bin/env python3
"""远端引擎探活 → DRAIN

为什么需要它：远端引擎死了，我们本机的网关还活着、/health 还报 active 0 / queued 0，
最小排队会**优先**挑这一组。实测（11-30）：
  非流式  网关回 502  → 路由 away() 命中，会自动改派
  流式    网关回 200（流里一个没有 code 的 error）→ 路由在发送响应头前改派
探活器直接检查引擎，提前摘掉故障节点。

规则：
  连续 FAILS 次探不到   → 竖 DRAIN-<name>，并记住「这个是我竖的」
  有运行中请求，两个 token 计数都停止增长超过并发对应的阈值 → 摘掉假死节点
  连续 OKS   次探得到   → 只撤自己竖的，人工竖的一律不碰
只用标准库。进程挂了不会影响路由（路由只看文件在不在）。
"""
import http.client
import json
import math
import os
import re
import socket
import stat
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

D = os.environ.get("FUSION_DEPLOY_DIR", "/opt/fusion-moa")
PROBER_SENTINEL = "prober-auto\n"


def load_engines():
    """Return plain-HTTP engine addresses and heavy lanes, keyed by DRAIN suffix."""
    override = os.environ.get("FUSION_PROBER_ENGINES_JSON")
    default_heavy = ["node1-b", "node2-b"]
    if override:
        # Example: {"node1-a": ["127.0.0.1", 19390]}
        peers = json.loads(override)
        heavy = default_heavy
    else:
        path = os.environ.get("FUSION_ROUTER_CONFIG", os.path.join(D, "backup_router.json"))
        try:
            with open(path, encoding="utf-8") as source:
                fusion = json.load(source)["fusion"]
        except FileNotFoundError:
            if "FUSION_ROUTER_CONFIG" in os.environ:
                raise
            return {"node1-a": ("127.0.0.1", 19390), "node1-b": ("127.0.0.1", 19400)}, default_heavy
        peers = {}
        heavy = fusion.get("heavy_lane_peers", default_heavy)
        for peer in fusion.get("peers", []):
            if not peer.get("metrics_url"):
                continue
            url = urlsplit(peer["metrics_url"])
            if url.scheme != "http" or not url.hostname or peer["name"] in peers:
                raise ValueError("expected unique peers with HTTP metrics URLs")
            peers[peer["name"]] = (url.hostname, url.port if url.port is not None else 80)
    if not isinstance(peers, dict) or not peers:
        raise ValueError("no engines configured for probing")
    engines = {}
    for name, (host, port) in peers.items():
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or not isinstance(host, str) or not host:
            raise ValueError("invalid engine name or host")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid engine port")
        engines[name] = (host, port)
    return engines, heavy


PEERS, _HEAVY_LANES = load_engines()

# /health 不要 API key（11-30 实测 200）。/v1/models 要 key，不能拿来探活，
# 否则 401 会被当成"死了"，全部一起摘掉。
PATH = "/health"
METRICS_PATH = "/metrics"
METRICS_TIMEOUT = float(os.environ.get("PROBER_METRICS_TIMEOUT", "2.0"))
METRICS_MAX_BYTES = 512 * 1024
STALL_SECONDS = float(os.environ.get("PROBER_STALL_SECONDS", "120.0"))
STALL_LOW_CONCURRENCY_MAX = int(os.environ.get("PROBER_STALL_LOW_CONCURRENCY_MAX", "3"))
STALL_SECONDS_LOW_CONCURRENCY = float(os.environ.get("PROBER_STALL_SECONDS_LOW_CONCURRENCY", "240.0"))
_DEFAULT_HEAVY_PEERS = ",".join(_HEAVY_LANES)
HEAVY_PEERS = frozenset(name.strip() for name in os.environ.get("PROBER_HEAVY_PEERS", _DEFAULT_HEAVY_PEERS).split(",")
                        if name.strip())
STALL_HEAVY_CONCURRENCY_MAX = int(os.environ.get("PROBER_STALL_HEAVY_CONCURRENCY_MAX", "4"))
STALL_SECONDS_HEAVY = float(os.environ.get("PROBER_STALL_SECONDS_HEAVY", "300.0"))
STALL_SINGLE_CONCURRENCY_MAX = int(os.environ.get("PROBER_STALL_SINGLE_CONCURRENCY_MAX", "1"))
STALL_SECONDS_SINGLE_CONCURRENCY = float(os.environ.get("PROBER_STALL_SECONDS_SINGLE_CONCURRENCY", "450.0"))
INTERVAL = 5.0
TIMEOUT = 2.0
FAILS = 2        # 连续失败几次才摘
OKS = 2          # 连续成功几次才放回

_PROGRESS_METRICS = (
    "vllm:num_requests_running",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)
# Per-step chunked-prefill/decode progress counters (increment every ~8K chunk on vLLM V1).
_OPTIONAL_PROGRESS_METRICS = (
    "vllm:iteration_tokens_total_count",
    "vllm:iteration_tokens_total_sum",
)
_ALL_PROGRESS_METRICS = _PROGRESS_METRICS + _OPTIONAL_PROGRESS_METRICS
_METRIC_SAMPLE = re.compile(
    r'(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)'
    r'(?:\{(?:[^"\\}]|"(?:[^"\\]|\\.)*")*\})?'
    r'[ \t]+(?P<value>[^ \t]+)(?:[ \t]+[+-]?[0-9]+)?'
)


def probe(host, port):
    conn = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=TIMEOUT)
        conn.request("GET", PATH)
        return conn.getresponse().status == 200
    except (OSError, socket.timeout, http.client.HTTPException):
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def parse_vllm_progress_metrics(body):
    if isinstance(body, bytes):
        try:
            body = body.decode("utf-8")
        except UnicodeDecodeError:
            return None
    totals = {}
    for line in body.splitlines():
        sample = _METRIC_SAMPLE.fullmatch(line.strip())
        if sample is None or sample["name"] not in _ALL_PROGRESS_METRICS:
            continue
        try:
            value = float(sample["value"])
        except ValueError:
            continue
        if math.isfinite(value) and value >= 0:
            name = sample["name"]
            totals[name] = totals.get(name, 0.0) + value
    if not all(name in totals for name in _PROGRESS_METRICS) or not all(map(math.isfinite, totals.values())):
        return None
    base = tuple(totals[name] for name in _PROGRESS_METRICS)
    if any(name in totals for name in _OPTIONAL_PROGRESS_METRICS):
        return base + tuple(totals.get(name, 0.0) for name in _OPTIONAL_PROGRESS_METRICS)
    return base


def probe_metrics(host, port):
    conn = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=METRICS_TIMEOUT)
        conn.request("GET", METRICS_PATH)
        response = conn.getresponse()
        if response.status != 200:
            return None
        body = response.read(METRICS_MAX_BYTES)
        if len(body) == METRICS_MAX_BYTES:
            # A capped scrape may end in the middle of a Prometheus sample.
            body = body[:body.rfind(b"\n") + 1]
        return parse_vllm_progress_metrics(body)
    except Exception:
        # Metrics are optional. Scrape failures must not interrupt health checks.
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def probe_peer(host, port):
    healthy = probe(host, port)
    metrics = probe_metrics(host, port) if healthy and STALL_SECONDS > 0 else None
    return {"healthy": healthy, "metrics": metrics}


def probe_all(peers, probe_fn=probe_peer):
    if not peers:
        return {}
    with ThreadPoolExecutor(max_workers=len(peers)) as pool:
        pending = {name: pool.submit(probe_fn, *address) for name, address in peers.items()}
        return {name: future.result() for name, future in pending.items()}


def say(event, **kw):
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    kw["event"] = event
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def _identity(info):
    return info.st_dev, info.st_ino


def _owned_drain_identity(flag):
    try:
        fd = os.open(flag, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_size <= 64:
                if handle.read(65) == PROBER_SENTINEL.encode("ascii"):
                    return _identity(info)
    except OSError:
        pass
    return None


class Prober:
    def __init__(self, directory=None, peers=None):
        self.directory = D if directory is None else directory
        self.peers = PEERS if peers is None else peers
        self.bad = dict.fromkeys(self.peers, 0)
        self.good = dict.fromkeys(self.peers, 0)
        self._stall_anchor = dict.fromkeys(self.peers, None)
        self._stalled = dict.fromkeys(self.peers, False)
        self.mine = set()
        self._identities = {}
        for name in self.peers:
            flag = os.path.join(self.directory, "DRAIN-" + name)
            owned = _owned_drain_identity(flag)
            if owned is not None:
                self.mine.add(name)
                self._identities[name] = owned

    def _stall_threshold(self, name, running):
        threshold = STALL_SECONDS
        if running <= STALL_LOW_CONCURRENCY_MAX:
            threshold = max(threshold, STALL_SECONDS_LOW_CONCURRENCY)
        if name in HEAVY_PEERS:
            if running <= STALL_HEAVY_CONCURRENCY_MAX:
                threshold = max(threshold, STALL_SECONDS_HEAVY)
            else:
                threshold = max(threshold, STALL_SECONDS_LOW_CONCURRENCY)
        if STALL_SINGLE_CONCURRENCY_MAX > 0 and running <= STALL_SINGLE_CONCURRENCY_MAX:
            threshold = max(threshold, STALL_SECONDS_SINGLE_CONCURRENCY)
        return threshold

    def _observe_progress(self, name, upstream, metrics, now):
        running, prompt_tokens, gen_tokens = metrics[:3]
        if running <= 0:
            self._stall_anchor[name] = None
            self._stalled[name] = False
            return
        progress = metrics[1:]
        anchor = self._stall_anchor[name]
        if anchor is None or anchor[1] != progress:
            self._stall_anchor[name] = (now, progress)
            self._stalled[name] = False
            return
        elapsed = now - anchor[0]
        # Long prefills at low concurrency can legitimately leave prompt/gen counters flat
        # until prefill completes; iteration_tokens_total_* advances every 8K chunk when present.
        threshold = self._stall_threshold(name, running)
        if elapsed >= threshold and not self._stalled[name]:
            self._stalled[name] = True
            extra = {}
            if len(metrics) >= 5:
                extra["iteration_count"] = metrics[3]
                extra["iteration_tokens"] = metrics[4]
            say("stall_detected", peer=name, upstream=upstream, running=running,
                stalled_seconds=round(elapsed, 1), stall_threshold=threshold, prompt_tokens=prompt_tokens,
                generation_tokens=gen_tokens, **extra)

    def step(self, results, now=None):
        if now is None:
            now = time.monotonic()
        for name, (host, port) in self.peers.items():
            flag = os.path.join(self.directory, "DRAIN-" + name)
            upstream = "%s:%d" % (host, port)
            result = results[name]
            if isinstance(result, dict):
                healthy, metrics = result["healthy"], result.get("metrics")
            else:
                healthy, metrics = result, None
            if not healthy or STALL_SECONDS <= 0:
                self._stall_anchor[name] = None
                self._stalled[name] = False
            elif metrics is not None:
                self._observe_progress(name, upstream, metrics, now)

            if healthy and not self._stalled[name]:
                self.good[name] += 1
                self.bad[name] = 0
                if self.good[name] < OKS or name not in self.mine:
                    continue
                owned = self._identities[name]
                event = "undrain"
                try:
                    if (_owned_drain_identity(flag) != owned
                            or _identity(os.stat(flag, follow_symlinks=False)) != owned):
                        event = "released"
                    else:
                        os.remove(flag)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    say("undrain_failed", peer=name, error=str(exc))
                    continue
                self.mine.remove(name)
                del self._identities[name]
                say(event, peer=name, upstream=upstream)
                continue

            if healthy and metrics is None:
                # A failed scrape cannot establish recovery from a known stall.
                continue
            self.bad[name] += 1
            self.good[name] = 0
            if self._stalled[name]:
                self.bad[name] = max(self.bad[name], FAILS)
            if self.bad[name] < FAILS or name in self.mine:
                continue
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="ascii", prefix=".DRAIN-" + name + ".tmp.",
                    dir=self.directory, delete=False,
                ) as handle:
                    tmp = handle.name
                    handle.write(PROBER_SENTINEL)
                    handle.flush()
                    os.fsync(handle.fileno())
                    owned = _identity(os.fstat(handle.fileno()))
                # Publish the complete sentinel without replacing an existing drain.
                os.link(tmp, flag)
            except FileExistsError:
                continue
            except OSError as exc:
                say("drain_failed", peer=name, error=str(exc))
                continue
            finally:
                if tmp is not None:
                    try:
                        os.unlink(tmp)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        say("drain_cleanup_failed", peer=name, error=str(exc))
            self.mine.add(name)
            self._identities[name] = owned
            reason = {"reason": "stall"} if self._stalled[name] else {}
            say("drain", peer=name, upstream=upstream, after_failures=self.bad[name], **reason)


def main():
    prober = Prober()
    say("start", peers=sorted(prober.peers), interval=INTERVAL, path=PATH,
        stall_seconds=STALL_SECONDS, stall_threshold=STALL_SECONDS,
        stall_threshold_low_concurrency=max(STALL_SECONDS, STALL_SECONDS_LOW_CONCURRENCY),
        stall_low_concurrency_max=STALL_LOW_CONCURRENCY_MAX,
        heavy_peers=sorted(HEAVY_PEERS),
        stall_threshold_heavy=max(STALL_SECONDS, STALL_SECONDS_HEAVY),
        stall_heavy_concurrency_max=STALL_HEAVY_CONCURRENCY_MAX,
        stall_threshold_single_concurrency=max(
            STALL_SECONDS, STALL_SECONDS_SINGLE_CONCURRENCY if STALL_SINGLE_CONCURRENCY_MAX > 0
            else STALL_SECONDS_LOW_CONCURRENCY),
        stall_single_concurrency_max=STALL_SINGLE_CONCURRENCY_MAX,
        tracks_iteration_tokens=True)
    while True:
        prober.step(probe_all(prober.peers))
        time.sleep(INTERVAL)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("stop")
        sys.exit(0)
