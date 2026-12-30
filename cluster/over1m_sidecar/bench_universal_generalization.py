"""Synthetic universal-mode replay. CLI defaults to offline. Explicit --live requires a guarded transport.

The scripted model knows how to solve each task, but never receives the answer key.
It must retrieve evidence via the actual workers, tools and sandbox. Its timings and
token counts describe local orchestration, not model inference or physical KV hits.
"""
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import sys
import threading
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "over1m_sidecar"

from .classifier import estimate_messages
from .config import Config
from .protocol import dumps
from .strategy_router import execute_universal
from .universal_common import input_cost
from .virtual_context import VirtualContext


def _chat(doc, task):
    return [{"role": "user", "content": doc}, {"role": "user", "content": task}]


def _policy(calibrated=False):
    task = ("Summarize all chapters and compare the certified limits across the full policy. "
            "Which region has the higher limit and how many hours separate them? "
            'Only JSON with keys "higher", "delta_hours".')
    rows = [f"Directive ID {i:06d}. Minor notices require a signed worksheet before "
            "handling the next sealed shipment.\n" for i in range(51_900 if calibrated else 34_000)]
    for i in range(0, len(rows), 340):
        rows[i] = f"# Chapter {i // 340} - Interregional transport policy\n"
    # Find the actual first semantic cut and preserve lengths and digit counts.
    doc = "".join(rows)
    cut = VirtualContext(_chat(doc, task)).build_shards()[0].char_range[1]
    ix = doc.count("\n", 0, cut)
    for k, direction, fact in ((ix - 1, -1, "North certified limit is 049 hours."),
                               (ix + 1, 1, "South certified limit is 072 hours.")):
        while rows[k].startswith("#"):
            k += direction
        rows[k] = f"Clause {k % 1000:03d}. {fact}".ljust(len(rows[k]) - 1) + "\n"
    doc = "".join(rows)
    shards = VirtualContext(_chat(doc, task)).build_shards()
    if not ("North certified" in shards[0].text and "South certified" not in shards[0].text
            and "North certified" in shards[1].text and "South certified" in shards[1].text):
        raise AssertionError("Comparative evidence must straddle the cut and share the overlap")
    return doc, [(task, dict(higher="South", delta_hours=23))]


def _trace(calibrated=False):
    rows = [f"Trip {i:06d}. The crew inspected the bow, adjusted cables and then loaded "
            "two dry provisions.\n" for i in range(54_000 if calibrated else 40_700)]
    rows[31] = "Vessel ORIEL was registered with codename=RAINCOAT.\n"
    rows[27_210 if calibrated else 20_710] = "The customs registration for RAINCOAT lists relay=AMBERFIN.\n"
    rows[-127] = "The terminal relay AMBERFIN was issued numeric key=583219.\n"
    task = ("Trace vessel ORIEL through its codename and relay to the final numeric key. "
            "Follow each link using search_context. Only JSON with keys codename, relay, key.")
    return "".join(rows), [(task, dict(codename="RAINCOAT", relay="AMBERFIN", key=583219))]


def _sources(calibrated=False):
    files = [f"=== File: src/calc_{i}.py ===\n" + "".join(
        f"def adjust_{j:04d}(value):\n    return value + {1000+i+j}  # updated by default policy rule\n"
        for j in range(183 if calibrated else 158)) for i in range(256)]
    files[6] = "=== File: src/config.py ===\ntimeout_s = 7\n"
    files[129] = ("=== File: src/router.py ===\nfrom . import config, worker\n"
                  "worker.wait(timeout_ms=config.timeout_s)\n")
    files[248] = ("=== File: src/worker.py ===\nimport time\n"
                  "def wait(timeout_ms):\n    time.sleep(timeout_ms / 1000)\n")
    task = ("Debug an unexpectedly short timeout. Locate src/config.py, src/router.py and "
            "src/worker.py and use sub_llm_batch to inspect all three in parallel. "
            "Which file passes incorrect units? Give the observed and intended waits in "
            "milliseconds and the missing multiplier. Only JSON with keys fault (basename), "
            "observed_ms, required_ms, factor.")
    return "".join(files), [(task, dict(fault="router.py", observed_ms=7, required_ms=7000, factor=1000))]


def _logs(calibrated=False):
    codes = ["E7" if i % 17 == 0 else "E9" if i % 13 == 0 else "OK" for i in range(25_000)]
    times = [100 + (i * 97 + i // 73) % 900 for i in range(len(codes))]
    doc = "".join(f"2026-09-25T{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}Z zone=gw-{i % 4} "
                  f"trace={i:06d} code={code} latency_ms={times[i]} action=refresh "
                  "replica=dc route=/v2/queue\n" for i, code in enumerate(codes))
    if calibrated:
        doc = doc.replace("zone=gw-", "gw")
    task = ("Use run_python_readonly on CONTEXT to count E7 and E9 codes separately and "
            "compute nearest-rank p95 and arithmetic mean of latency_ms for all log lines, "
            "including successes. Round mean to 4 decimal places. Only JSON with keys E7, E9, p95, mean.")
    expected = dict(E7=codes.count("E7"), E9=codes.count("E9"), p95=sorted(times)[23_749],
                    mean=round(sum(times) / len(times), 4))
    return doc, [(task, expected)]


def _survey(calibrated=False):
    rows = [f"Survey leg {i:06d}. Calibrate the optical transit and confirm both surveyors "
            "record matching readings.\n" for i in range(51_800 if calibrated else 36_000)]
    for i in range(0, len(rows), 300):
        rows[i] = f"# Route {i // 300}\n"
    for i, site, height in [(182, "Mica", 202), (15_768, "Rill", 721), (len(rows) - 97, "Glen", 147)]:
        rows[i] = f"Certified summit {site} elevation={height} m.\n"
    return "".join(rows), [
        ("Summarize all routes. Compare all certified summits and identify the highest. "
         "Only JSON with keys highest (name), height_m.", dict(highest="Rill", height_m=721)),
        ("Compare all routes again. Which certified summit was lowest and how much lower "
         "was it than the highest from your last answer? Only JSON with keys lowest (name), "
         "difference_m.", dict(lowest="Glen", difference_m=574)),
    ]


_CALCULATE = """vals = [int(x) for x in re.findall('latency_ms=([0-9]+)', CONTEXT)]
counts = Counter(re.findall('code=([A-Z0-9]+)', CONTEXT))
result = (counts['E7'], counts['E9'], sorted(vals)[math.ceil(0.95*len(vals))-1], round(statistics.mean(vals), 4))"""


def _match(pattern: str, evidence: str) -> re.Match[str]:
    match = re.search(pattern, evidence)
    if match is None:
        raise AssertionError("Missing required evidence from workspace")
    return match


def _answer(scenario, evidence, turn):
    if scenario == 1:
        limits = {name: int(n) for name, n in re.findall(r"(\w+) certified limit is (\d+)", evidence)}
        if len(limits) != 2:
            raise AssertionError("Missing joint comparison")
        return dict(higher=max(limits, key=limits.__getitem__),
                    delta_hours=max(limits.values()) - min(limits.values()))
    if scenario == 2:
        chain = {k: _match(k + r"=(\w+)", evidence)[1] for k in ("codename", "relay", "key")}
        return dict(chain, key=int(chain["key"]))
    if scenario == 3:
        # Require the parallel sub-readers themselves to supply the evidence.
        batch = evidence.split("[sub_llm_batch]\n", 1)[1].splitlines()[0]
        files = [entry["answer"] for entry in json.loads(batch)]
        evidence = "\n".join(files)
        n = int(_match(r"timeout_s = (\d+)", evidence)[1])
        multiplier = int(_match(r"time.sleep\(timeout_ms / (\d+)", evidence)[1])
        faulty = next(src for src in files if "worker.wait(timeout_ms=config.timeout_s)" in src)
        filename = _match(r"=== File: src/(\w+\.py) ===", faulty)[1]
        return dict(fault=filename, observed_ms=n, required_ms=n * multiplier, factor=multiplier)
    if scenario == 4:
        match = _match(r"\((\d+), (\d+), (\d+), ([\d.]+)\)", evidence)
        return dict(E7=int(match[1]), E9=int(match[2]), p95=int(match[3]), mean=float(match[4]))
    peaks = {site: int(n) for site, n in re.findall(r"Certified summit (\w+) elevation=(\d+)", evidence)}
    if len(peaks) != 3:
        raise AssertionError("Missing elevation")
    if turn == 1:
        return dict(highest=max(peaks, key=peaks.__getitem__), height_m=max(peaks.values()))
    prior = int(_match(r'"height_m":(\d+)', evidence)[1])
    return dict(lowest=min(peaks, key=peaks.__getitem__), difference_m=prior - min(peaks.values()))


def _explore(scenario, results):
    def search(query):
        return "search_context", dict(query=query, mode="literal", top_k=4)

    if scenario == 2 and len(results) < 3:
        if not results:
            return [search("ORIEL")]
        field = "codename" if len(results) == 1 else "relay"
        return [search(_match(field + r"=(\w+)", results[-1])[1])]
    if scenario == 3:
        if not results:
            return [search(f"=== File: src/{name}.py") for name in ("config", "router", "worker")]
        if len(results) == 3:
            starts = [json.loads(r)[0]["char_start"] for r in results]
            question = "Quote the timeout setting, call, or conversion."
            tasks = [dict(char_start=s, char_end=s + 180, question=question) for s in starts]
            return [("sub_llm_batch", dict(tasks=tasks))]
    if scenario == 4 and not results:
        return [("run_python_readonly", dict(code=_CALCULATE))]
    return []


def _scripted(scenario, turn, messages, tools=None, **options):
    user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
    reply: dict = dict(role="assistant", content=None)
    if tools:
        results = [m["content"] for m in messages if m["role"] == "tool"]
        jobs = _explore(scenario, results)
        if jobs:
            reply["tool_calls"] = [
                dict(id=f"step_{len(results)}_{i}", type="function", function=dict(name=name, arguments=dumps(args)))
                for i, (name, args) in enumerate(jobs)]
        else:
            reply["content"] = "Use the retrieved records and computed results."
    elif user.startswith("[SHARD_METADATA "):
        shard = user.split("\n\n[CURRENT_TASK]")[0]
        if scenario == 1:
            limits = re.findall(r"\w+ certified limit is \d+ hours", shard)
            reply["content"] = "\n".join(limits) if len(limits) == 2 else "NO_EVIDENCE"
        else:
            peaks = re.findall(r"Certified summit \w+ elevation=\d+ m", shard)
            reply["content"] = "\n".join(peaks) or "NO_EVIDENCE"
    elif user.startswith("[SUB_CONTEXT "):
        reply["content"] = user.split("\n", 1)[1].split("\n\n[CURRENT_TASK]")[0]
    else:
        reply["content"] = dumps(_answer(scenario, user, turn))
    prompt = input_cost(messages, dict(options, tools=tools) if tools else options)
    output = estimate_messages([reply])
    return dict(choices=[dict(message=reply, finish_reason="tool_calls" if reply.get("tool_calls") else "stop")],
                usage=dict(prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt+output))


class _Meter:
    """Fingerprint actual worker prefixes, never synthesize usage cache counters."""
    def __init__(self, transport):
        self.transport = transport
        self.lock = threading.Lock()
        self.calls = self.sub = self.total = 0
        self.maps = []
        self.affinity = []
        self.cache_counts = []
        self.prefix_est = self.map_est = 0
        self.tools = []

    def __call__(self, messages, **options):
        user = messages[1]["content"] if len(messages) > 1 else ""
        result = self.transport(messages, **options)
        with self.lock:
            self.calls += 1
            self.cache_counts.append((result["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
            self.total += result["usage"]["prompt_tokens"] + result["usage"]["completion_tokens"]
            reply = result["choices"][0]["message"]
            allowed = {t["function"]["name"] for t in options.get("tools", [])}
            for call in reply.get("tool_calls") or []:
                name = call["function"]["name"]
                self.tools.append(name if name in allowed else "unknown")
            if isinstance(user, str) and user.startswith("[SUB_CONTEXT "):
                self.sub += 1
            if isinstance(user, str) and user.startswith("[SHARD_METADATA "):
                prefix, marker, _ = user.partition("\n\n[CURRENT_TASK]\n")
                if not marker:
                    raise AssertionError("Missing task suffix")
                digest = hashlib.sha256((dumps(messages[0]) + prefix).encode()).hexdigest()
                # Reproduce the router snapshot's compact (role, content) serialization.
                canonical = dumps([(m["role"], m["content"]) for m in messages]).encode()
                self.affinity.append(hashlib.sha256(canonical[:65536]).digest())
                self.prefix_est += estimate_messages([messages[0], dict(messages[1], content=prefix)])
                self.map_est += estimate_messages(messages)
                usage = result["usage"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                self.maps.append((digest, usage["prompt_tokens"], cached))
        return result

    def stats(self):
        size = sum(n for _, n, _ in self.maps)
        hits = [n for _, _, n in self.maps]
        cached = sum(hits) if hits and all(type(n) is int for n in hits) else None
        cached_all = sum(self.cache_counts) if all(type(n) is int for n in self.cache_counts) else None
        return dict(calls=self.calls, cached_tokens=cached_all, tools=self.tools, sub_calls=self.sub,
                    map_calls=len(self.maps),
                    map_prefix_share_est=round(self.prefix_est/self.map_est, 6) if self.map_est else None,
                    map_prompt_tokens=size, map_cached_tokens=cached,
                    map_cache_rate=round(cached / size, 6) if size and cached is not None else None)


def _score(answer, expected):
    try:
        return json.loads(answer) == expected
    except (TypeError, ValueError):
        return False


# Qwen tokenizer text counts (special tokens excluded), bound to exact documents.
# Measurement is independent of both the sidecar estimator and upstream call usage.
_CALIBRATION = {
    "0ffb1f5c54bf262d": 1_243_795,
    "15341879e7362bef": 1_349_975,
    "4f2fce4ae4e638bd": 1_253_323,
    "30f3b851d2a9db0b": 1_300_000,
    "a886cc1f1d816bea": 1_291_739,
}


def run_suite(llm_call=None, *, on_row=None, scenarios=None, calibrated=False):
    """Run all five cases once. Transport exceptions propagate to the live safety gate."""
    cfg = Config(enable_specialized_plugins=False, max_fanout=4, deadline_seconds=300)
    rows: list[dict] = []
    for scenario, build in enumerate((_policy, _trace, _sources, _logs, _survey), 1):
        if scenarios is not None and scenario not in scenarios:
            continue
        doc, turns = build(calibrated)
        # A changed shard boundary can move the injected policy clauses. Only
        # report measured document tokens for an exact match to a calibration.
        measured = _CALIBRATION.get(hashlib.sha256(doc.encode()).hexdigest()[:16]) if calibrated else None
        previous: list[str] = []
        affinity: list[bytes] = []
        messages = [{"role": "user", "content": doc}]
        for turn, (task, expected) in enumerate(turns, 1):
            messages.append({"role": "user", "content": task})
            body = dict(model="qwen4-35b-a3b", messages=messages.copy(), temperature=0,
                        max_tokens=1024, response_format={"type": "json_object"})
            input_est = estimate_messages(messages)
            if not calibrated and not 1_200_000 <= input_est <= 1_500_000:
                raise AssertionError(f"Scenario {scenario}: {input_est} tokens estimated")
            meter = _Meter(partial(_scripted, scenario, turn) if llm_call is None else llm_call)
            start = time.monotonic()
            if hasattr(llm_call, "deadline"):
                llm_call.deadline = start + cfg.deadline_seconds
            result, strategy = execute_universal(body, cfg, meter, start + cfg.deadline_seconds)
            wall = time.monotonic() - start
            reply = result["choices"][0]["message"]
            usage = result["usage"]
            total = usage["prompt_tokens"] + usage["completion_tokens"]
            if total != meter.total:
                raise AssertionError("Missing upstream usage in aggregate")
            row = dict(scenario=scenario, turn=turn, strategy=strategy, correct=_score(reply.get("content"), expected),
                       wall_s=round(wall, 6), input_est=input_est, prompt_tokens=usage["prompt_tokens"],
                       completion_tokens=usage["completion_tokens"], total_tokens=total,
                       document_tokens=measured, amplification=round(total / (measured or input_est), 6),
                       **meter.stats())
            # Comparing a whole policy and calculating an exact delta needs both stages.
            expected_mode = {1: "hybrid", 5: "mapreduce"}.get(scenario, "rlm")
            if strategy != "universal_" + expected_mode:
                raise AssertionError(f"Unexpected strategy for scenario {scenario}")
            prefixes = sorted(d for d, _, _ in meter.maps)
            if turn == 2:
                row["identical_prefixes"] = prefixes == previous and bool(prefixes)
                row["stable_prefix_fraction"] = len(set(prefixes) & set(previous)) / max(1, len(previous))
                row["router_affinity_matches"] = len(set(meter.affinity) & set(affinity))
                row["speedup"] = round(rows[-1]["wall_s"] / wall, 4)
            previous, affinity = prefixes, meter.affinity
            messages.append(reply)
            rows.append(row)
            if on_row:
                on_row(row)
    return rows


if __name__ == "__main__":
    import argparse
    import os
    from .bench_live import guarded_suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrated", action="store_true", help="Use the Qwen tokenizer-sized inputs")
    parser.add_argument("--live", action="store_true", help="After offline checks, require idle dashboard and key")
    args = parser.parse_args()
    metrics = run_suite(calibrated=args.calibrated)
    print(json.dumps(metrics, indent=2))
    if not (all(r["correct"] for r in metrics) and metrics[-1]["identical_prefixes"]
            and metrics[-1]["router_affinity_matches"] == metrics[-1]["map_calls"]
            and metrics[2]["sub_calls"] == 3 and "run_python_readonly" in metrics[3]["tools"]):
        raise SystemExit("Offline verification failed")
    if args.live:
        completed: list[dict] = []
        status, rows = guarded_suite(partial(run_suite, calibrated=args.calibrated, on_row=completed.append),
                                     os.getenv("OVER1M_BENCH_HOST"), os.getenv("REPLAY_API_KEY"))
        if not rows:
            rows = completed
        print(json.dumps(dict(live=status, rows=rows), indent=2))
        if status.startswith("aborted"):
            raise SystemExit(1)
