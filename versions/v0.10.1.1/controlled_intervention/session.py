"""Local, single-decision intervention sessions; never a public Gateway control.

The inherited orchestrator still owns execution, Compact and Recovery. Only its
private consult seam receives a frozen memo and one assigned reviewer subset.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping
from uuid import UUID, uuid4, uuid5

import httpx
from collective_research.observer import usage_fields

from v0948_next.analyst_coordinator import InMemoryCallKeyLedger
from v0948_next.collective_solver import collect_candidates
from v0948_next.context_compact import CompactCheckpoint
from v0948_next.evidence_episode import EpisodeState
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint
from v0948_next.proposal_review import REVIEW_INSTRUCTION, REVIEW_ROLES, review_guidance, review_packet
from v0948_next.task_identity import GenericTaskIdentity, resolve_task_identity

from .contracts import Assignment, SharedMemo


def _json_copy(value):
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def export_configuration(orch) -> dict[str, Any]:
    """Export constructor inputs, never a live client, trace, or mutable alias."""
    return _json_copy({
        "executor": asdict(orch.executor),
        "analysts": {actor: asdict(endpoint) for actor, endpoint in orch.analysts.items()},
        "run_id": orch.run_id,
        "analyst_deadline_seconds": orch.analyst_deadline_seconds,
        "analyst_max_tokens": orch.coordinator.max_tokens,
        "executor_timeout_seconds": orch.executor_timeout_seconds,
        "executor_max_tokens": orch.executor_max_tokens,
        "output_recovery_max_tokens": orch.output_recovery_max_tokens,
        "panel_integrator_actor": orch.panel_integrator_actor,
        "default_collaboration_mode": orch.default_collaboration_mode,
        "solver_profiles": orch.solver_profiles,
        "panel_strategy": orch.panel_strategy,
        "proposal_review_profiles": orch.proposal_review_profiles,
        "coordination_mode": orch.coordination_observer.mode,
    })


def _constructor(configuration, trace_path, client):
    config = _json_copy(configuration)
    config["executor"] = ModelEndpoint(**config["executor"])
    config["analysts"] = {actor: ModelEndpoint(**endpoint)
                          for actor, endpoint in config["analysts"].items()}
    return dict(config, trace_path=trace_path, client=client)


def make_base(configuration, trace_path, client) -> GenericMOAOrchestrator:
    return GenericMOAOrchestrator(**_constructor(configuration, trace_path, client))


def export_task_state(orch, identity) -> dict[str, Any]:
    task_id = identity.internal_task_id
    ledger = orch.coordinator.call_key_ledger
    if not isinstance(ledger, InMemoryCallKeyLedger):
        raise ValueError("snapshot requires an exportable in-memory coordinator ledger")
    with ledger._lock:
        consumed = sorted(ledger._consumed)
    episode = orch._hard_episode_by_task.get(task_id)
    checkpoint = orch._compact_checkpoints.get(task_id)
    matching = []
    for key, history in orch.coordination_observer.histories.items():
        try:
            if str(uuid5(UUID(key[2]), identity.external_task_id)) == key[3]:
                matching.append({"key": list(key), "history": deepcopy(history)})
        except (ValueError, TypeError, IndexError):
            continue
    prior = ({"status": "captured", **matching[0]} if len(matching) == 1 else
             {"status": "unavailable", "reason": "ambiguous_attempt_history" if matching
              else "no_linked_completed_request_history"})
    return _json_copy({
        "identity": asdict(identity),
        "initial_panel_seen": task_id in orch._initial_panel_tasks,
        "soft_stall_intervened": task_id in orch._soft_stall_intervened_tasks,
        "last_soft_stall_round": orch._last_soft_stall_round.get(task_id),
        "hard_episode": asdict(episode) if episode is not None else None,
        "compact_checkpoint": asdict(checkpoint) if checkpoint is not None else None,
        "coordinator_consumed_call_keys": consumed,
        "counters": {key: value for key, value in vars(orch).items()
                     if key.endswith("_count") and type(value) is int},
        "observer_prior_state": prior,
    })


def restore_task_state(orch, state, identity) -> None:
    """Restore a detached task snapshot, rebasing only its identity keys."""
    state = _json_copy(state)
    task_id = identity.internal_task_id
    for flag, attribute in (("initial_panel_seen", "_initial_panel_tasks"),
                            ("soft_stall_intervened", "_soft_stall_intervened_tasks")):
        getattr(orch, attribute).discard(task_id)
        if state[flag]:
            getattr(orch, attribute).add(task_id)
    orch._last_soft_stall_round.pop(task_id, None)
    if state["last_soft_stall_round"] is not None:
        orch._last_soft_stall_round[task_id] = state["last_soft_stall_round"]
    orch._hard_episode_by_task.pop(task_id, None)
    if state["hard_episode"] is not None:
        episode = state["hard_episode"]
        episode["selected_hypothesis_ids"] = tuple(episode["selected_hypothesis_ids"])
        orch._hard_episode_by_task[task_id] = EpisodeState(**episode)
    orch._compact_checkpoints.discard(task_id)
    if state["compact_checkpoint"] is not None:
        checkpoint = {**state["compact_checkpoint"], "task_id": task_id}
        orch._compact_checkpoints._checkpoints[task_id] = CompactCheckpoint(**checkpoint)
    orch.coordinator.call_key_ledger = InMemoryCallKeyLedger(
        set(state["coordinator_consumed_call_keys"]))
    for key, value in state["counters"].items():
        if not key.endswith("_count") or type(value) is not int or type(getattr(orch, key, None)) is not int:
            raise ValueError("unsupported snapshot counter")
        setattr(orch, key, value)
    prior = state["observer_prior_state"]
    if prior["status"] == "captured":
        key = list(prior["key"])
        key[3] = str(uuid5(UUID(key[2]), identity.external_task_id))
        orch.coordination_observer.histories[tuple(key)] = deepcopy(prior["history"])


def _request_identity(state, request):
    identity = GenericTaskIdentity(**state["identity"])
    resolved = resolve_task_identity(request["messages"], request.get("metadata"))
    if identity.internal_task_id != resolved.internal_task_id:
        raise ValueError("saved request does not match snapshot task identity")
    return identity


def _check_configuration(configuration):
    if configuration.get("panel_strategy") != "proposal_review":
        raise ValueError("private intervention requires the inherited proposal_review strategy")
    if set(configuration.get("analysts", {})) != set(REVIEW_ROLES):
        raise ValueError("private intervention requires D16, D9 and D13 endpoints")
    profiles = configuration.get("proposal_review_profiles", {})
    if "proposal" not in profiles or set(profiles.get("reviewers", {})) != set(REVIEW_ROLES):
        raise ValueError("snapshot must include all original memo/reviewer profiles")


def _reject_disabled(body):
    metadata = body.get("metadata") or {}
    moa = metadata.get("moa") or {}
    if moa.get("enabled") is False or (body.get("moa") or {}).get("enabled") is False:
        raise ValueError("explicit moa.enabled=false cannot be overridden")


def _effective_context(orch, identity, request):
    raw = deepcopy(request["messages"])
    reused, _ = orch._compact_checkpoints.reuse(identity.internal_task_id, raw)
    return deepcopy(reused if reused is not None else raw)


class SharedMemoError(ValueError):
    """A failed single memo generation, with bounded known cost evidence only."""

    def __init__(self, detail):
        super().__init__("shared Memo generation did not complete; no branch may substitute a memo")
        proposal = detail.get("proposal")
        proposal = proposal if isinstance(proposal, Mapping) else {}
        usage = proposal.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        elapsed = detail.get("elapsed_seconds")
        status = proposal.get("status_code")
        finish = proposal.get("finish_reason")
        self.cost = {
            "usage": {key: value if type(value := usage.get(key)) is int and value >= 0 else None
                      for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "elapsed_seconds": elapsed if type(elapsed) in (int, float)
            and math.isfinite(elapsed) and elapsed >= 0 else None,
            "status_code": status if type(status) is int and 100 <= status <= 599 else None,
            "finish_reason": finish if isinstance(finish, str) and finish in {
                "stop", "length", "max_tokens", "tool_calls", "function_call", "content_filter"} else None,
        }


async def prepare_shared_memo(configuration, gateway_state, request, client, trace_path,
                              source="measured_d12_generation") -> SharedMemo:
    """Generate exactly one completed memo, without an executor turn or reviews."""
    _check_configuration(configuration)
    _reject_disabled(request)
    identity = _request_identity(gateway_state, request)
    orch = make_base(configuration, trace_path, client)
    try:
        restore_task_state(orch, gateway_state, identity)
        for profile in orch.proposal_review_profiles["reviewers"].values():
            profile["enabled"] = False
        effective = _effective_context(orch, identity, request)
        budget = orch.analyst_deadline_seconds
        guidance, analyst = await GenericMOAOrchestrator._consult_review(
            orch, deepcopy(request), effective, deepcopy(request["messages"]),
            public_model=request.get("model", "Fusion-MOA"),
            task_id=identity.internal_task_id, deadline=time.monotonic() + budget)
        detail = analyst.get("review", {})
        proposal = detail.get("proposal", {})
        try:
            parsed = json.loads(guidance.rsplit("\n", 1)[1])
            memo = parsed["consult_memo"]
            if (parsed != {"consult_memo": memo, "reviews": []}
                    or guidance != review_guidance(memo, [])
                    or proposal.get("finish_reason") != "stop"
                    or detail.get("candidates") != []
                    or analyst.get("request_count") != 0):
                raise ValueError("invalid canonical memo guidance")
            elapsed = float(detail["elapsed_seconds"])
            return SharedMemo(
                schema_version="fusion.intervention.memo.v1", memo_id=uuid4(),
                condition="shared_precomputed", content=memo, finish_reason="stop",
                elapsed_seconds=elapsed, auxiliary_budget_seconds=budget,
                review_budget_seconds=max(0.0, budget - elapsed),
                usage=usage_fields({"usage":proposal.get("usage")}), source=source)
        except (IndexError, KeyError, TypeError, ValueError):
            raise SharedMemoError(detail) from None
    finally:
        await orch.aclose()


_AUTHORITY = object()


class IsolatedAuthorization:
    """An in-process Runner capability, not a serialized/HTTP authorization flag."""

    __slots__ = ("_authority",)

    def __init__(self, authority=None):
        if authority is not _AUTHORITY:
            raise PermissionError("create an explicit local isolation capability")
        self._authority = authority

    @classmethod
    def create(cls):
        return cls(_AUTHORITY)


def _request_comparison(body, *, followup=False):
    normalized = _json_copy(body)
    if followup:
        normalized.pop("messages", None)
    metadata = normalized.get("metadata")
    if isinstance(metadata, dict):
        for key in ("task_id", "instance_id", "task_name", "collective_scope"):
            metadata.pop(key, None)
        if followup and isinstance(metadata.get("moa"), dict):
            metadata["moa"].pop("mode", None)
            if not metadata["moa"]:
                metadata.pop("moa")
        if not metadata:
            normalized.pop("metadata", None)
    return normalized


class _InterventionOrchestrator(GenericMOAOrchestrator):
    async def _consult_review(self, body, executor_base, raw_messages, *, public_model, task_id, deadline):
        session = self._private_session
        if not session._target_active or session._consumed:
            return await super()._consult_review(
                body, executor_base, raw_messages, public_model=public_model,
                task_id=task_id, deadline=deadline)
        # Claim before the first await. Failure/cancellation never reassigns a retry.
        session._consumed = True
        session._target_request_index = session._request_ordinal
        if executor_base != session._frozen_context or raw_messages != session._request["messages"]:
            session._protocol_errors.append("effective_context_mismatch")
            raise ValueError("target effective execution context differs from frozen snapshot")
        started = time.monotonic()
        deadline = min(deadline, started + session._memo.review_budget_seconds)
        profiles = deepcopy(self.proposal_review_profiles["reviewers"])
        for actor, profile in profiles.items():
            profile["enabled"] = actor in session._assignment.members
        class DispatchClient:
            # A local proxy records dispatch before transport awaits, including
            # cancellation. It never mutates or assumes ownership of the client.
            async def post(proxy, url, **kwargs):
                system = kwargs["json"]["messages"][0]["content"]
                actor = next(actor for actor in session._assignment.members
                             if system == REVIEW_INSTRUCTION + REVIEW_ROLES[actor][1]
                             + profiles[actor].get("candidate_instructions", ""))
                record = {"actor": actor, "model": kwargs["json"]["model"],
                          "purpose": "review", "request_count": 1}
                session._dispatch.append(record)
                try:
                    response = await self.client.post(url, **kwargs)
                    record["status_code"] = response.status_code
                    return response
                except BaseException as exc:
                    record["error_type"] = type(exc).__name__
                    raise

        candidates = await collect_candidates(
            client=DispatchClient(), analysts=self.analysts, profiles=profiles,
            context_messages=executor_base, raw_messages=raw_messages, tools=[],
            deadline=deadline, context_override=review_packet(executor_base, raw_messages, session._memo.content),
            roles=REVIEW_ROLES, instructions=REVIEW_INSTRUCTION,
            observation_purpose="review")
        session._candidates = deepcopy(candidates)
        detail = {
            "strategy": "proposal_review", "status": "memo_only_ready",
            "proposal": {"status_code": 200, "finish_reason": "stop",
                         "usage": deepcopy(session._memo.usage),
                         "content_chars": len(session._memo.content),
                         "elapsed_seconds": session._memo.elapsed_seconds,
                         "shared_memo_id": str(session._memo.memo_id)},
            "available_count": sum(c["status"] == "ok" and bool(c["content"].strip()) for c in candidates),
            "candidates": [{**{k: v for k, v in c.items() if k != "content"},
                            "content_chars": len(c["content"])} for c in candidates],
            "elapsed_seconds": round(time.monotonic() - started, 6),
        }
        return review_guidance(session._memo.content, candidates), {
            "attempted": True, "request_count": sum(c["request_count"] for c in candidates),
            "selected_hypothesis_ids": [], "review": detail, "status": detail["status"]}


class PrivateSession:
    def __init__(self, authorization, assignment, memo, configuration, gateway_state,
                 request, client, trace_path, observation_path):
        if type(authorization) is not IsolatedAuthorization or getattr(authorization, "_authority", None) is not _AUTHORITY:
            raise PermissionError("a Runner-held local isolation capability is required")
        _check_configuration(configuration)
        _reject_disabled(request)
        _request_identity(gateway_state, request)
        self._assignment = Assignment.model_validate(assignment.model_dump(mode="json"))
        self._memo = SharedMemo.model_validate(memo.model_dump(mode="json"))
        if self._assignment.memo_id != self._memo.memo_id:
            raise ValueError("assignment does not reference the frozen shared Memo")
        if self._memo.auxiliary_budget_seconds != configuration["analyst_deadline_seconds"]:
            raise ValueError("shared Memo budget differs from inherited configuration")
        self._request = _json_copy(request)
        self._identity = GenericTaskIdentity(str(assignment.attempt_id), str(assignment.attempt_id), "metadata.task_id")
        self._orchestrator = _InterventionOrchestrator(**{
            **_constructor(configuration, trace_path, client),
            # B0 measures every arm, including captures from production Off.
            # Shadow observes actual calls; it never executes a learned policy.
            "coordination_mode": "shadow",
            "coordination_log_path": str(observation_path)})
        self._orchestrator._private_session = self
        restore_task_state(self._orchestrator, gateway_state, self._identity)
        self._frozen_context = _effective_context(self._orchestrator, self._identity, self._request)
        self._prior = deepcopy(gateway_state["observer_prior_state"])
        self._orchestrator.coordination_observer.histories.clear()
        if self._prior["status"] == "captured":
            scope = (str(assignment.run_id), str(assignment.trial_id), str(assignment.attempt_id),
                     str(uuid5(assignment.attempt_id, self._identity.external_task_id)))
            self._orchestrator.coordination_observer.histories[scope] = deepcopy(self._prior["history"])
            self._prior["status"] = "rebased"
        self._base_request_count = self._orchestrator.request_count
        self._request_ordinal = 0
        self._target_request_index = None
        self._claimed = self._consumed = self._target_active = self._closed = False
        self._dispatch, self._candidates, self._protocol_errors = [], [], []
        self._lock = asyncio.Lock()
        self._sidecar = Path(observation_path).with_suffix(".assignment.jsonl")
        self._write_private({"event": "assignment", "assignment": self._assignment.model_dump(mode="json"),
                             "observer_prior_state": self._prior["status"]})

    def _write_private(self, event):
        self._sidecar.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode()
        descriptor = os.open(self._sidecar, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        try:
            if os.write(descriptor, data) != len(data):
                raise OSError("incomplete private assignment append")
        finally:
            os.close(descriptor)

    async def complete(self, body, stream_sink=None):
        if self._closed:
            raise RuntimeError("private session is closed")
        try:
            _reject_disabled(body)
        except ValueError:
            self._reject_protocol("explicit_collaboration_disabled",
                                  "explicit moa.enabled=false cannot be overridden")
        target = not self._claimed
        if _request_comparison(body, followup=not target) != _request_comparison(self._request, followup=not target):
            self._reject_protocol("target_request_mismatch" if target else "followup_request_invariant_mismatch",
                                  "request differs from the registered snapshot contract")
        copied = _json_copy(body)
        if copied.get("stream") is True and copied.get("tools"):
            # Match the unchanged public Gateway's tool-stream boundary:
            # buffer the native-tool generation, serialize final SSE outside.
            copied["stream"] = False
            copied.pop("stream_options", None)
        elif (copied.get("stream") is True and stream_sink is not None
              and isinstance(self._orchestrator.client._transport, httpx.MockTransport)):
            self._reject_protocol("offline_no_tool_stream_requires_an_explicit_stream_transport",
                                  "offline no-tool streaming is not backed by the supplied mock client")
        self._claimed = True  # Before lock acquisition or any other await.
        async with self._lock:
            if self._closed:
                raise RuntimeError("private session is closed")
            self._request_ordinal += 1
            self._target_active = target
            metadata = copied.setdefault("metadata", {})
            metadata["task_id"] = self._identity.external_task_id
            metadata["collective_scope"] = {
                "run_id": str(self._assignment.run_id), "trial_id": str(self._assignment.trial_id),
                "attempt_id": str(self._assignment.attempt_id)}
            moa = metadata.setdefault("moa", {})
            moa["mode"] = "always" if target else "auto"
            try:
                return await self._orchestrator.complete(
                    copied, identity=self._identity, public_model=self._request.get("model", "Fusion-MOA"),
                    managed=True, stream_sink=stream_sink)
            finally:
                self._target_active = False
                self._write_private({"event": "receipt", **self.receipt()})

    def _reject_protocol(self, code, message):
        self._protocol_errors.append(code)
        self._write_private({"event": "protocol_violation", "code": code,
                             "session_request_index": self._request_ordinal + 1})
        raise ValueError(message)

    async def aclose(self):
        async with self._lock:
            self._closed = True
            await self._orchestrator.aclose()

    def receipt(self):
        return _json_copy({
            "consumed": self._consumed, "assignment_id": str(self._assignment.assignment_id),
            "attempt_id": str(self._assignment.attempt_id), "action": self._assignment.action,
            "request_index": self._target_request_index, "session_request_index": 1 if self._consumed else None,
            "prior_orchestrator_request_count": self._base_request_count,
            "completed_session_requests": self._request_ordinal,
            "shared_memo_id": str(self._memo.memo_id), "review_budget_seconds": self._memo.review_budget_seconds,
            "dispatch": self._dispatch, "candidates": self._candidates,
            "observer_prior_state": self._prior["status"], "protocol_errors": self._protocol_errors,
            "observation_mode": "shadow", "observation_privately_enabled": True,
            "sidecar_path": str(self._sidecar),
        })


def create_session(authorization, assignment: Assignment, memo: SharedMemo, configuration,
                   gateway_state, request, client, trace_path, observation_path) -> PrivateSession:
    return PrivateSession(authorization, assignment, memo, configuration, gateway_state,
                          request, client, trace_path, observation_path)
