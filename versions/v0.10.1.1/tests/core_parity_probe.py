"""Shared real-orchestrator scenarios, HTTP fixtures and observer normalization."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path


SCENARIOS = ("proposal_all", "proposal_partial", "proposal_zero", "proposal_memo_failed",
             "proposal_always_parallel", "recovery_success", "recovery_still_length",
             "compact_length_lifecycle", "proposal_soft_stall")
# auto mode, no initial panel: 17 distinct tool cycles reach the inherited periodic
# Soft Stall (>= 16 cycles), the production path of every non-forced consult; its
# expert context lands in traces[i].analyst.review, not in traces[i].collective.
SOFT_STALL_CYCLES = 17
ACTORS = ("D16", "D9", "D13")
MEMO = "NEXT ACTION: inspect current setting. VERIFIED STATE: request updated. UNRESOLVED: confirm result."
OPINIONS = {"D16": "NO_CHANGE", "D9": "NO_ALTERNATIVE", "D13": "STATE_OK"}
SAMPLING = {
    "temperature": 0.61, "top_p": 0.83, "top_k": 17, "min_p": 0.03,
    "presence_penalty": 0.2, "repetition_penalty": 1.07,
    "chat_template_kwargs": {"enable_thinking": True},
}
TOOLS = [{"type": "function", "function": {
    "name": "inspect", "description": "Inspect one setting without changing it.",
    "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                   "required": ["key"]},
}}]


def tool_message(call_id: str, key: str) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": call_id, "type": "function",
        "function": {"name": "inspect", "arguments": json.dumps({"key": key})},
    }]}


def history(*, long: bool = False, parallel: bool = False, soft_stall: bool = False) -> list[dict]:
    messages = [
        {"role": "system", "content": "Keep verified work. Never change the workspace."},
        {"role": "developer", "content": "Use native inspect calls; preserve role boundaries."},
        {"role": "user", "content": "Inspect the configured setting; do not edit files."},
    ]
    if soft_stall:
        # Distinct calls and results: no exact action/result cycle, only a long tool loop.
        for index in range(SOFT_STALL_CYCLES):
            messages.extend([
                tool_message(f"cycle-{index}", f"setting-{index}"),
                {"role": "tool", "tool_call_id": f"cycle-{index}", "name": "inspect",
                 "content": f"observed setting-{index}=value-{index}"},
            ])
        return messages
    for index in range(10 if long else 2):
        messages.extend([
            tool_message(f"history-{index}", f"setting-{index}"),
            {"role": "tool", "tool_call_id": f"history-{index}", "name": "inspect",
             "content": f"observed setting-{index}=value-{index}"},
        ])
    if parallel:
        # An error result, a mid-task user constraint, then a parallel 2-call batch;
        # the request ends on returned tool results like a harness continuation.
        messages.extend([
            tool_message("history-missing", "missing-setting"),
            {"role": "tool", "tool_call_id": "history-missing", "name": "inspect",
             "content": "error: setting missing-setting not found"},
            {"role": "user", "content": "Constraint update: never inspect secret-* settings."},
            {"role": "assistant", "content": "Inspecting two settings in parallel.", "tool_calls": [
                tool_message(f"parallel-{index}", key)["tool_calls"][0]
                for index, key in enumerate(("setting-a", "setting-b"))]},
            {"role": "tool", "tool_call_id": "parallel-0", "name": "inspect",
             "content": "observed setting-a=alpha"},
            {"role": "tool", "tool_call_id": "parallel-1", "name": "inspect",
             "content": "observed setting-b=beta"},
        ])
        return messages
    messages.extend([
        {"role": "assistant", "content": "The earlier inspection is complete."},
        {"role": "user", "content": "Now inspect current-setting, retaining prior constraints."},
    ])
    return messages


def envelope(model: str, content: str | None = "Completed.", *, finish: str = "stop",
             message: dict | None = None) -> dict:
    return {
        "id": "chatcmpl-offline-fixture", "object": "chat.completion", "created": 1700000000,
        "model": model, "choices": [{"index": 0, "finish_reason": finish,
                                    "message": message or {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
    }


def text_content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content)
    return content or ""


async def run_scenario(name: str, runtime, httpx, trace_dir: Path) -> dict:
    requests, results, states, events, inputs = [], [], [], [], []
    reviews_dispatched = set()
    all_reviews_started = asyncio.Event()
    executor_calls = 0
    proposal = name.startswith("proposal_")
    compact = name == "compact_length_lifecycle"

    async def upstream(request):
        nonlocal executor_calls
        body = json.loads(request.content)
        system = text_content(body["messages"][0])
        actor = body["model"]
        phase = ("memo" if "[MOA internal Current Action Memo" in system else
                 "compact" if "read-only context compactor" in system else
                 "review" if actor in ACTORS else "executor")
        requests.append({"method": request.method, "url": str(request.url),
                         "phase": phase, "body": deepcopy(body)})
        if phase == "memo":
            if name == "proposal_memo_failed":
                return httpx.Response(503, json={"error": {"message": "fixture memo unavailable"}})
            return httpx.Response(200, json=envelope(actor, MEMO))
        if phase == "review":
            # A sequential implementation cannot satisfy this barrier: all three
            # actual HTTP calls must be in flight before any review can complete.
            reviews_dispatched.add(actor)
            if reviews_dispatched == set(ACTORS):
                all_reviews_started.set()
            await asyncio.wait_for(all_reviews_started.wait(), timeout=1)
            if name == "proposal_zero" or (name == "proposal_partial" and actor == "D9"):
                return httpx.Response(503, json={"error": {"message": "fixture reviewer unavailable"}})
            if name == "proposal_partial" and actor == "D13":
                return httpx.Response(200, json=envelope(actor, "UNFINISHED REVIEW", finish="length"))
            return httpx.Response(200, json=envelope(actor, OPINIONS[actor]))
        if phase == "compact":
            segment = json.loads(body["messages"][1]["content"])["assigned_segment"]
            indices = [item["message_index"] for item in segment]
            return httpx.Response(200, json=envelope(actor, f"Observed fixture messages {indices}."))
        executor_calls += 1
        if compact and executor_calls == 1:
            return httpx.Response(400, json={"error": {
                "type": "context_length_exceeded", "message": "maximum context length exceeded",
            }})
        if (name.startswith("recovery_") and executor_calls == 1) or (
            name == "recovery_still_length" and executor_calls == 2
        ) or (compact and executor_calls in (2, 3)):
            return httpx.Response(200, json=envelope(actor, f"unfinished-{executor_calls}", finish="length"))
        if (proposal and executor_calls == 1) or name == "recovery_success" or (
            compact and executor_calls == 4
        ):
            return httpx.Response(200, json=envelope(
                actor, finish="tool_calls", message=tool_message("next-inspection", "current-setting"),
            ))
        return httpx.Response(200, json=envelope(actor))

    async def sink(event):
        events.append(deepcopy(event))

    profiles = {
        "proposal": {"max_tokens": 192, "temperature": 0.37},
        "reviewers": {actor: {"max_tokens": 96 + index, "timeout_seconds": 5,
                              "temperature": 0.11 + index / 10}
                      for index, actor in enumerate(ACTORS)},
    }
    trace_path = trace_dir / f"{name}.jsonl"
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        orchestrator = runtime.GenericMOAOrchestrator(
            executor=runtime.ModelEndpoint("D12", "https://offline.invalid/D12/v1"),
            analysts={actor: runtime.ModelEndpoint(actor, f"https://offline.invalid/{actor}/v1")
                      for actor in ACTORS},
            run_id="offline-core-parity", trace_path=trace_path, client=client,
            analyst_deadline_seconds=5, analyst_max_tokens=144,
            executor_timeout_seconds=9, executor_max_tokens=2048,
            output_recovery_max_tokens=128, panel_strategy="proposal_review",
            proposal_review_profiles=profiles,
        )
        always = name == "proposal_always_parallel"
        soft_stall = name == "proposal_soft_stall"
        messages = history(long=compact, parallel=always, soft_stall=soft_stall)
        body = {"model": "fusion-moa-v0948-general", "messages": messages,
                "metadata": {"task_id": f"offline-{name}",
                             "moa": {"mode": "always" if always else
                                     "auto" if soft_stall else
                                     "initial_panel" if proposal else "auto"}},
                "tools": deepcopy(TOOLS), "tool_choice": "auto", "parallel_tool_calls": False,
                "max_tokens": 4000, "reasoning_effort": "high", "stream": False, **deepcopy(SAMPLING)}
        identity = runtime.resolve_task_identity(messages, body["metadata"])
        turns = 3 if compact else 2 if proposal else 1
        for turn in range(turns):
            if turn:
                previous = results[-1]["payload"]["choices"][0]["message"]
                messages.append(deepcopy(previous))
                for call in previous.get("tool_calls") or []:
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "name": "inspect", "content": f"fresh-result-{turn}"})
                messages.append({"role": "user", "content": f"Continue same task, turn {turn}."})
            inputs.append(deepcopy(body))
            result = await orchestrator.complete(
                body, identity=identity, public_model="fusion-moa-v0948-general",
                managed=True, stream_sink=sink,
            )
            results.append(asdict(result))
            checkpoint = orchestrator._compact_checkpoints.get(identity.internal_task_id)
            states.append({
                "metrics": orchestrator.metrics(),
                "checkpoint": asdict(checkpoint) if checkpoint is not None else None,
                "initial_panel_marked": identity.internal_task_id in orchestrator._initial_panel_tasks,
                "task_identity": asdict(identity),
            })
        await orchestrator.aclose()
    return {"inputs": inputs, "profiles": profiles, "requests": requests,
            "results": results, "states": states, "events": events,
            "traces": [json.loads(line) for line in trace_path.read_text().splitlines()],
            "budgets": {
                "analyst_deadline_seconds": orchestrator.analyst_deadline_seconds,
                "analyst_max_tokens": orchestrator.coordinator.max_tokens,
                "executor_timeout_seconds": orchestrator.executor_timeout_seconds,
                "executor_max_tokens": orchestrator.executor_max_tokens,
                "output_recovery_max_tokens": orchestrator.output_recovery_max_tokens,
            }}


CHILD_VERSION = "v0.10.1.1"
CONTEXT_VIEW_EVENTS = ("actual_action", "expert_completion")
_OBSERVER_ID_KEYS = frozenset({
    "event_id", "observer_session_id", "run_id", "trial_id", "attempt_id", "task_id",
    "request_id", "decision_id", "collaboration_id", "call_id", "stream_id",
})
_OBSERVER_ID_LISTS = frozenset({"call_ids", "tool_name_refs"})
_OBSERVER_CLOCKS = frozenset({"observed_at_ns", "elapsed_seconds", "request_wall_seconds",
                              "sum_model_call_seconds", "remaining_event_seconds"})


def normalize_observations(events):
    """Observer JSONL of one scenario, comparable across processes and checkouts.

    Removes only ``data.context_view`` of actual_action/expert_completion. Random
    UUIDs (including uuid5 tool-name refs keyed by a random attempt id) are renamed
    by first appearance, which keeps every equality relation between them; wall
    clocks are masked; trace byte offsets become their rank within the scenario
    (line lengths include measured durations, so absolute offsets are not stable).
    """
    events = deepcopy(events)
    for event in events:
        if event.get("event_type") in CONTEXT_VIEW_EVENTS and isinstance(event.get("data"), dict):
            event["data"].pop("context_view", None)
    names: dict[str, str] = {}
    offsets = sorted({event["data"]["trace_ref"]["byte_offset"] for event in events
                      if isinstance((event.get("data") or {}).get("trace_ref"), dict)
                      and isinstance(event["data"]["trace_ref"].get("byte_offset"), int)})

    def rename(value):
        if not isinstance(value, str):
            return value
        return names.setdefault(value, f"<id-{len(names) + 1}>")

    def walk(value, key=None):
        if isinstance(value, dict):
            return {name: walk(value[name], name) for name in sorted(value)}
        if isinstance(value, list):
            return [rename(item) if key in _OBSERVER_ID_LISTS else walk(item) for item in value]
        if key in _OBSERVER_ID_KEYS:
            return rename(value)
        if key in _OBSERVER_CLOCKS:
            return "<clock>" if value is not None else None
        if key == "byte_offset" and isinstance(value, int):
            return f"<trace-line-{offsets.index(value)}>"
        return value

    return [walk(event) for event in events]
