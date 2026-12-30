"""Task-oriented universal planning. No scenario labels or document parsers."""
import re
import time

from .classifier import parts
from .config import Over1MRescueError
from .tier2_moa_rlm import check_time, sum_usage
from .universal_common import check_fixed, complete, fits_prompt, input_cost
from .universal_mapreduce import UniversalMapReduceExecutor
from .universal_prepass import universal_prepass
from .universal_rlm import UniversalRLMExecutor
from .validation import validate_contract
from .virtual_context import VirtualContext


_GLOBAL = re.compile(
    r"\b(?:summari[sz]\w*|synthesi\w*|overview|comprehensive|compare|comparison|"
    r"audit|contrast|all chapters|entire (?:document|corpus)|full review)\b"
    r"|总结|综述|汇总|比较|对比|全面|审计|全文", re.I)
_EXACT = re.compile(
    r"\b(?:counts?|counting|how many|occurrences?|frequency|line[ -]?(?:numbers?|no|offsets?)|"
    r"which lines?|what lines?|calculate|compute|percentile|p\d{2}|mean|median|sum|arithmetic)\b"
    r"|计数|统计|计算|平均|求和|多少|行号|第几行|出现次数", re.I)
_TARGETED = re.compile(
    r"\b(?:trace|debug|root cause|pinpoint|lookup|locate|multi[- ]hop)\b|定位|追踪|溯源|排查", re.I)


def _image_cap(body, target):
    # Reserve space for instructions and schema even on small test windows.
    return min(32, max(0, (target - input_cost([], body) - 512) // 1000))


def _prepare(messages, cap, mode="auto"):
    compact, stats = universal_prepass(messages, image_cap=cap)
    if stats["duplicate_blocks"]:
        # Exact tasks must not enter the native shortcut with missing occurrences.
        last = next((m for m in reversed(messages) if m["role"] == "user"), None)
        if mode != "auto" or any(
                _EXACT.search(part.get("text", ""))
                for m in messages if m is last or m["role"] in ("system", "developer")
                for part in parts(m["content"]) if part.get("type") in ("text", "input_text")):
            return universal_prepass(messages, image_cap=cap, deduplicate=False)
    return compact, stats


def select_strategy(vctx, body, mode="auto", target_max_tokens=850000, *, normalized=False):
    """Also accept a raw VirtualContext for standalone policy queries."""
    if mode in ("rlm", "mapreduce", "hybrid"):
        return "universal_" + mode
    if mode != "auto":
        raise Over1MRescueError("Unsupported universal strategy")
    messages = vctx.messages
    if not normalized:
        messages, _ = _prepare(messages, _image_cap(body, target_max_tokens))
    if not normalized and fits_prompt(messages, body, target_max_tokens, native=True):
        return "universal_prepass_native"
    # Previous chat answers and document examples are weak intent signals.
    question = vctx.current_task
    if _TARGETED.search(question) or not _GLOBAL.search(question):
        return "universal_rlm"
    # Avoid copying a massive body into shards just to decide against scanning it.
    if sum(s.token_est for s in vctx.segments) > 3_600_000 or len(vctx.build_shards(verify_tokens=False)) > 6:
        return "universal_rlm"
    return "universal_hybrid" if _EXACT.search(question) else "universal_mapreduce"


def plan_universal(body, cfg, mode="auto"):
    validate_contract(body)
    target = cfg.target_max_tokens
    cap = _image_cap(body, target)
    messages, stats = _prepare(body["messages"], cap, mode)
    if mode == "auto" and fits_prompt(messages, body, target, native=True):
        return "universal_prepass_native", messages, stats
    # Exact computation and line coordinates need every original occurrence.
    if stats["duplicate_blocks"]:
        messages, _ = universal_prepass(body["messages"], image_cap=cap, deduplicate=False)
    vctx = VirtualContext(messages)
    check_fixed(vctx, body, target)
    return select_strategy(vctx, body, mode, target, normalized=True), vctx, stats


def execute_universal(body, cfg, llm_call, deadline, mode="auto", *, on_ready=None, tier="green"):
    check_time(deadline)
    plan = plan_universal(body, cfg, mode)
    return execute_plan(plan, body, cfg, llm_call, deadline, on_ready, mode=mode, tier=tier)


def execute_plan(plan, body, cfg, llm_call, deadline, on_ready=None, *, mode="auto", tier="green"):
    strategy, context, stats = plan
    check_time(deadline)
    if on_ready:
        on_ready(strategy, stats)
    target = cfg.target_max_tokens
    fanout = min(2, cfg.max_fanout) if tier == "yellow" else cfg.max_fanout
    if strategy == "universal_prepass_native":
        result = complete(llm_call, context, body, deadline, target)
    elif strategy == "universal_mapreduce":
        result = UniversalMapReduceExecutor(llm_call, fanout, target).run(
            context, body, deadline)
    else:
        records, usages = "", []
        if strategy == "universal_hybrid":
            records, usages = UniversalMapReduceExecutor(llm_call, fanout, target).gather(
                context, body, deadline)
        try:
            result = UniversalRLMExecutor(llm_call, fanout, target).run(
                context, body, deadline, initial_evidence=records, initial_usages=usages)
        except Over1MRescueError as exc:
            if not (strategy == "universal_rlm" and mode == "auto" and tier == "green"
                    and str(exc).startswith("No workspace progress for two turns")
                    and sum(s.token_est for s in context.segments) <= 1_650_000
                    and deadline - time.monotonic() >= 90):
                raise
            stalled_usage = exc.usages
        else:
            return result, strategy

        # Leave the exception handler before allocating shards so the workspace
        # traceback and its prompt buffers can be collected.
        strategy = "universal_rlm_fallback_mr"
        if on_ready:
            on_ready(strategy, stats)
        result = UniversalMapReduceExecutor(llm_call, fanout, target).run(context, body, deadline)
        result = dict(result, usage=sum_usage([*stalled_usage, result["usage"]]))
    return result, strategy
