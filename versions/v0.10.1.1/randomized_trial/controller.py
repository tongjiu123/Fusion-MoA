"""Private whole-trial assignment; never a public or learned policy override.

One inherited orchestrator owns the entire fresh trial. The preassigned members
affect only the preregistered consult points: distinct tool-bearing external
request ordinals (``consult_points``; default ``[2]``, the legacy single target,
the second distinct tool-bearing request). A point is eligible only when its
request contains the completed tool exchange returned by the previous task
request; an ineligible point is recorded and never shifted to a later request.
Each point consumes at most one forced consult; retried requests do not create
another. A point may carry a private expert context view override for its one
consult. No checkpoint, shared Memo or environment replay.

A forced point takes the gateway's direct path, which keeps a hard-stall
episode but never stores guidance into it. When such an episode has no guidance
yet, the point's guidance is stored there (trial-only), so later inherited
requests of the same stall reuse it exactly as production reuses a reactive
consult's guidance. A point whose request ends by cancellation (including the
whole-trial deadline) or error is finalized as ``cancelled``/``error``.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time
from uuid import UUID

import httpx

from collective_context.views import VIEW_MODES
from collective_research.contracts import ACTIONS
from collective_research.observer import CURRENT
from controlled_intervention.session import (
    _check_configuration, _constructor, _reject_disabled, export_task_state,
)
from v0948_next.evidence_snapshot import evaluate_collaboration_gate_v093 as evaluate_structural_gate
from v0948_next.gateway_integration import GenericMOAOrchestrator
from v0948_next.request_controls import normalize_request_body
from v0948_next.task_identity import resolve_task_identity


def _copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _save(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def _completed_exchange(messages, previous_calls):
    """Only observed protocol structure; not a claim that a tool succeeded."""
    if not previous_calls:
        return False
    pending = {call["id"]: call for call in previous_calls}
    introduced, completed = set(), set()
    def same_call(left, right):
        try:
            a, b = left["function"], right["function"]
            return (left.get("type") == right.get("type") == "function"
                    and a["name"] == b["name"]
                    and json.loads(a["arguments"]) == json.loads(b["arguments"]))
        except (KeyError, TypeError, ValueError):
            return False
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                if call.get("id") in pending and same_call(call, pending[call["id"]]):
                    introduced.add(call["id"])
        elif message.get("role") == "tool" and message.get("tool_call_id") in introduced:
            completed.add(message["tool_call_id"])
    return completed == set(pending)


CONSULT_SCHEDULE_VERSION = "consult_points.v1"
# The legacy target, and the required first consult point of any schedule.
TARGET_EXTERNAL_REQUEST = 2
_POINT_KEYS = {"point_index", "task_request_index", "action", "context_view"}
_LEGACY_INELIGIBLE = "ineligible_second_request_no_completed_exchange"
_POINT_INELIGIBLE = "ineligible_no_completed_exchange"


def consult_schedule(assignment):
    """Validated preregistered consult points; the legacy single target if absent."""
    action = assignment.get("action")
    target = assignment.get("target_external_request", TARGET_EXTERNAL_REQUEST)
    if type(target) is not int or target != TARGET_EXTERNAL_REQUEST:
        raise ValueError("the target external request must be the second distinct task request")
    if assignment.get("consult_schedule_version", CONSULT_SCHEDULE_VERSION) != CONSULT_SCHEDULE_VERSION:
        raise ValueError("unsupported consult schedule version")
    points = assignment.get("consult_points")
    if points is None:
        return [{"point_index": 0, "task_request_index": target, "action": action, "context_view": None}]
    if not isinstance(points, list) or not points:
        raise ValueError("consult_points must be a non-empty preregistered list")
    schedule = []
    for index, point in enumerate(points):
        if not isinstance(point, dict) or set(point) != _POINT_KEYS:
            raise ValueError("each consult point needs exactly point_index, task_request_index, action and context_view")
        ordinal = point["task_request_index"]
        if type(point["point_index"]) is not int or point["point_index"] != index:
            raise ValueError("consult point indices must be 0..n-1 in order")
        if type(ordinal) is not int or (schedule and ordinal <= schedule[-1]["task_request_index"]):
            raise ValueError("consult points must be sorted unique task request ordinals")
        if not isinstance(point["action"], str) or point["action"] not in ACTIONS:
            raise ValueError("unknown preassigned consult point action")
        if point["context_view"] is not None and point["context_view"] not in VIEW_MODES:
            raise ValueError("unknown consult point context view")
        schedule.append(dict(point))
    if schedule[0]["task_request_index"] != target:
        raise ValueError("the first consult point must be the target external request")
    return schedule


class _TrialOrchestrator(GenericMOAOrchestrator):
    async def _consult_review(self, body, executor_base, raw_messages, *, public_model, task_id, deadline):
        owner = self._trial_controller
        index = owner._active_point
        if index is None or owner._points[index]["consumed"]:
            return await super()._consult_review(body, executor_base, raw_messages,
                public_model=public_model, task_id=task_id, deadline=deadline)
        point, state = owner._schedule[index], owner._points[index]
        state["consumed"] = True
        started = time.monotonic()
        deadline = min(deadline, owner._absolute_deadline())
        detail = state["detail"] = {"status": "started", "auxiliary_seconds_at_entry": max(0, deadline-started),
                                    "remaining_agent_seconds_at_target": max(0, owner._absolute_deadline()-started),
                                    "memo_condition": "independent_per_trial_same_policy"}
        original = self.proposal_review_profiles
        previous_view, previous_annotation = self._context_view_override, self._consult_annotation
        self.proposal_review_profiles = deepcopy(original)
        members = ACTIONS[point["action"]]
        for actor, profile in self.proposal_review_profiles["reviewers"].items():
            profile["enabled"] = actor in members
        if point["context_view"] is not None:
            self._context_view_override = point["context_view"]
        self._consult_annotation = {"point_index": point["point_index"],
            "task_request_index": point["task_request_index"], "assigned_action": point["action"],
            "assignment_id": owner._assignment.get("assignment_id"), "context_view": point["context_view"]}
        context = CURRENT.get()
        if context is not None:
            # Join key into observations.jsonl for exactly this request/decision.
            for key in ("request_id", "decision_id"):
                value = getattr(context, key, None)
                state["observer_" + key] = value if isinstance(value, str) else None
        # The direct path already created/kept (stall admitted) or dropped the
        # hard episode before this consult; the gate itself is pure.
        episodes = getattr(self, "_hard_episode_by_task", {})
        entry_episode = episodes.get(task_id)
        state["stall_admitted"] = entry_episode is not None
        state["episode_reused"] = entry_episode is not None and entry_episode is owner._episode_at_entry
        state["episode_guidance_stored"] = False
        try:
            metadata = body.get("metadata")
            reason = evaluate_structural_gate(raw_messages, metadata if isinstance(metadata, dict) else {}).reason
            state["stall_reason"] = reason if isinstance(reason, str) else None
        except Exception:
            state["stall_reason"] = None
        call_start = len(context.calls) if context is not None else 0
        try:
            guidance, analyst = await super()._consult_review(body, executor_base, raw_messages,
                public_model=public_model, task_id=task_id, deadline=deadline)
            episode = episodes.get(task_id)
            if episode is not None and not episode.guidance:
                # Later requests of this stall reuse it, as after a reactive consult.
                episode.guidance = guidance
                state["episode_guidance_stored"] = bool(guidance)
            detail.update(deepcopy(analyst.get("review", {})))
            memo_elapsed = detail.get("proposal", {}).get("elapsed_seconds")
            if type(memo_elapsed) in (int, float) and math.isfinite(memo_elapsed):
                detail["remaining_agent_seconds_after_memo"] = max(0, owner._absolute_deadline()-started-memo_elapsed)
                detail["remaining_auxiliary_seconds_after_memo"] = max(0, deadline-started-memo_elapsed)
            detail["guidance"] = guidance
            if guidance:
                detail["delivered_packet"] = json.loads(guidance.rsplit("\n", 1)[1])
            return guidance, analyst
        except BaseException as error:
            detail.update(status="cancelled" if isinstance(error, asyncio.CancelledError)
                          else "error", error_type=type(error).__name__)
            raise
        finally:
            self.proposal_review_profiles = original
            self._context_view_override = previous_view
            self._consult_annotation = previous_annotation
            detail["wall_seconds"] = time.monotonic()-started
            detail["remaining_agent_seconds_after_consult"] = max(0, owner._absolute_deadline()-time.monotonic())
            if context is not None:
                state["calls"] = [deepcopy({key: value for key, value in call.items()
                    if not key.startswith("_")}) for call in context.calls[call_start:]]


class TrialController:
    def __init__(self, configuration, assignment, trace_path, observation_path, output_dir,
                 *, client=None, deadline=None, deadline_provider=None):
        _check_configuration(configuration)
        if deadline is not None and deadline_provider is not None:
            raise ValueError("provide one whole-trial deadline source")
        self._assignment = _copy(assignment)
        action = assignment.get("action")
        if action not in ACTIONS:
            raise ValueError("unknown preassigned collaboration action")
        for key in ("run_id", "trial_id", "attempt_id"):
            UUID(str(assignment[key]))
        self._task_id = assignment.get("task_id", str(assignment["attempt_id"]))
        if not isinstance(self._task_id, str) or not self._task_id.strip():
            raise ValueError("an explicit opaque task_id is required")
        self._members = ACTIONS[action]
        if "members" in assignment and tuple(assignment["members"]) != self._members:
            raise ValueError("assigned members disagree with the registered action")
        self._schedule = consult_schedule(self._assignment)
        self._point_at = {point["task_request_index"]: index for index, point in enumerate(self._schedule)}
        self._points = [{"status": "not_reached_yet", "attempted": False, "consumed": False,
                         "arrival_index": None, "detail": {}, "calls": [],
                         "observer_request_id": None, "observer_decision_id": None,
                         "stall_admitted": None, "stall_reason": None, "episode_reused": None,
                         "episode_guidance_stored": None}
                        for _ in self._schedule]
        self._active_point = None
        self._episode_at_entry = None
        self._deadline = None
        self._deadline_provider = deadline_provider
        if deadline is not None:
            self.set_deadline(deadline)
        self._output = Path(output_dir)
        self._output.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._observation_path = Path(observation_path)
        self._orchestrator = _TrialOrchestrator(**{
            **_constructor(configuration, Path(trace_path), client),
            "coordination_mode": "shadow", "coordination_log_path": str(observation_path)})
        self._orchestrator._trial_controller = self
        self._lock = asyncio.Lock()
        self._closed = False
        self._ordinal = self._arrivals = 0
        self._last_task_request = None
        self._previous_calls = []
        self._requests, self._errors = [], []
        _save(self._output / "controller-assignment.json", self._assignment)

    def set_deadline(self, value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("whole-trial deadline must be a finite monotonic timestamp")
        if self._deadline is not None and value != self._deadline:
            raise ValueError("whole-trial deadline cannot be reset")
        self._deadline = float(value)

    def _absolute_deadline(self):
        if self._deadline is None and self._deadline_provider is not None:
            self.set_deadline(self._deadline_provider())
        if self._deadline is None:
            raise ValueError("whole-trial deadline must be supplied before execution")
        return self._deadline

    async def complete(self, body, stream_sink=None):
        if self._closed:
            raise RuntimeError("private trial is closed")
        # Each request, Memo, review and recovery shares this *same* Agent wall
        # clock. The external runner also terminates outstanding tools at it.
        remaining = self._absolute_deadline()-time.monotonic()
        if remaining <= 0:
            self._errors.append("agent_deadline_exhausted")
            self._write_receipt()
            raise TimeoutError("whole-trial Agent deadline exhausted")
        try:
            return await asyncio.wait_for(self._complete(body, stream_sink), timeout=remaining)
        except (asyncio.TimeoutError, TimeoutError) as exc:
            self._errors.append("agent_deadline_exhausted")
            self._write_receipt()
            raise TimeoutError("whole-trial Agent deadline exhausted") from exc

    async def _complete(self, body, stream_sink):
        async with self._lock:
            if self._closed:
                raise RuntimeError("private trial is closed")
            self._arrivals += 1
            index = self._arrivals
            record = {"arrival_index": index, "status": "received",
                      "remaining_agent_seconds_at_arrival": max(0, self._absolute_deadline()-time.monotonic())}
            self._requests.append(record)
            _save(self._output / f"request-{index:04d}.json", body)
            point, eligible = None, False
            try:
                # Reject either explicit disable spelling before normalization
                # can merge a conflicting top-level control over metadata.
                _reject_disabled(body)
                request = normalize_request_body(_copy(body))
                metadata = request["metadata"]
                if metadata.get("task_id") != self._task_id:
                    raise ValueError("request must carry the registered stable task_id")
                identity = resolve_task_identity(request["messages"], metadata)
                if identity.source != "metadata.task_id":
                    raise ValueError("fallback task identity is not allowed in a controlled trial")
                is_task = bool(request.get("tools"))
                duplicate = is_task and request == self._last_task_request
                if is_task and not duplicate:
                    self._ordinal += 1
                    self._last_task_request = deepcopy(request)
                record.update(task_request_index=self._ordinal if is_task else None,
                              task_request=is_task, retry_of_previous_task_request=duplicate)
                # Only a new distinct ordinal can reach a point, once; an
                # ineligible point is recorded and never moved to a later request.
                point = self._point_at.get(self._ordinal) if is_task and not duplicate else None
                eligible = point is not None and _completed_exchange(request["messages"], self._previous_calls)
                if point is not None:
                    self._points[point].update(attempted=eligible, arrival_index=index,
                        status="assigned" if eligible else _POINT_INELIGIBLE)
                record["consult_point_index"] = point
                self._active_point = point if eligible else None
                metadata["collective_scope"] = {key: str(self._assignment[key])
                    for key in ("run_id", "trial_id", "attempt_id")}
                # Initial prefix collaboration remains identical in every arm;
                # only the points' assigned subsets differ. Auto elsewhere.
                mode = "always" if eligible else "initial_panel" if is_task and self._ordinal == 1 else "auto"
                metadata.setdefault("moa", {})["mode"] = mode
                record["execution_mode"] = mode
                if request.get("stream") is True and request.get("tools"):
                    request["stream"] = False
                    request.pop("stream_options", None)
                elif (request.get("stream") is True and stream_sink is not None
                      and isinstance(self._orchestrator.client._transport, httpx.MockTransport)):
                    raise ValueError("offline no-tool streaming requires a stream transport")
                _save(self._output / f"state-before-{index:04d}.json", export_task_state(self._orchestrator, identity))
                _save(self._output / f"effective-request-{index:04d}.json", request)
                # Distinguishes a stall episode kept from an earlier request.
                self._episode_at_entry = (getattr(self._orchestrator, "_hard_episode_by_task", {})
                                          .get(identity.internal_task_id) if eligible else None)
                result = await self._orchestrator.complete(request, identity=identity,
                    public_model=request.get("model", "Fusion-MOA"), managed=True, stream_sink=stream_sink)
                _save(self._output / f"response-{index:04d}.json", result.payload)
                record.update(status="returned", http_status=result.status_code)
                if is_task and 200 <= result.status_code < 300:
                    choice = (result.payload.get("choices") or [{}])[0]
                    self._previous_calls = deepcopy((choice.get("message") or {}).get("tool_calls") or [])
                if eligible:
                    state = self._points[point]
                    state["status"] = "consulted" if state["consumed"] else "assigned_not_consumed"
                return result
            except BaseException as error:
                ended = "cancelled" if isinstance(error, asyncio.CancelledError) else "error"
                record.update(status=ended, error_type=type(error).__name__)
                # An in-flight point (e.g. cut by the whole-trial deadline) is
                # final; ``consumed`` and the consult detail are kept as they are.
                if eligible and self._points[point]["status"] == "assigned":
                    self._points[point]["status"] = ended
                raise
            finally:
                self._active_point = None
                self._episode_at_entry = None
                self._write_receipt()

    def _write_receipt(self):
        descriptor = os.open(self._output / "controller-receipts.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(self.receipt(), ensure_ascii=False, allow_nan=False)+"\n")

    async def aclose(self):
        async with self._lock:
            self._closed = True
            for state in self._points:
                if state["status"] == "not_reached_yet":
                    state["status"] = "not_reached"
            await self._orchestrator.aclose()
            self._write_receipt()

    def receipt(self):
        def dispatch(calls):
            return [call for call in calls if call.get("purpose") == "review" and call.get("dispatched")]
        # Legacy target_* fields keep their meaning for the FIRST point.
        first, target = self._points[0], self._schedule[0]
        points = [{"point_index": point["point_index"], "task_request_index": point["task_request_index"],
                   "action": point["action"], "context_view": point["context_view"],
                   "status": state["status"], "attempted": state["attempted"], "consumed": state["consumed"],
                   "arrival_index": state["arrival_index"], "detail": state["detail"], "calls": state["calls"],
                   "dispatch": dispatch(state["calls"]),
                   "observer_request_id": state["observer_request_id"],
                   "observer_decision_id": state["observer_decision_id"],
                   "stall_admitted": state["stall_admitted"], "stall_reason": state["stall_reason"],
                   "episode_reused": state["episode_reused"],
                   "episode_guidance_stored": state["episode_guidance_stored"]}
                  for point, state in zip(self._schedule, self._points)]
        return _copy({"schema_version": "fusion.randomized_trial.controller.v1",
            "consult_schedule_version": CONSULT_SCHEDULE_VERSION,
            "assignment": self._assignment,
            "target_status": _LEGACY_INELIGIBLE if first["status"] == _POINT_INELIGIBLE else first["status"],
            "target_attempted": first["attempted"], "consult_consumed": first["consumed"],
            "external_task_requests": self._ordinal, "arrivals": self._arrivals,
            "target_request_index": target["task_request_index"] if first["attempted"] else None,
            "target_detail": first["detail"], "target_calls": first["calls"],
            "dispatch": dispatch(first["calls"]),
            "consult_points": points,
            "requests": self._requests, "errors": self._errors,
            "memo_condition": "independent_per_trial_same_policy",
            "prefix_policy": "inherited_initial_panel", "followup_policy": "inherited_auto",
            "whole_trial_deadline": self._deadline, "observation_mode": "shadow",
            "observation_path": str(self._observation_path),
            "raw_content_private": True, "production_policy_changed": False})
