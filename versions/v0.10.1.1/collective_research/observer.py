"""Request-local, read-only coordination observation. Off is the inherited path.

No model calls, semantic task classifier, outcome inference, or active policy.
Events are buffered until request end, so disk I/O never consumes an auxiliary
deadline. Late cancelled children cannot mutate a closed collector.
"""

from __future__ import annotations

from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from functools import wraps
import asyncio
import json
import math
import os
from pathlib import Path
import secrets
import time
from typing import Any, Mapping
from uuid import UUID, uuid5

from .contracts import ACTIONS, Action, DecisionState, EVENT_SCHEMA


CURRENT: ContextVar[Any] = ContextVar("fusion_collective_request", default=None)
CURRENT_CALL: ContextVar[Any] = ContextVar("fusion_collective_call", default=None)
SAMPLING = ("max_tokens", "temperature", "top_p", "top_k", "min_p", "presence_penalty",
            "repetition_penalty", "reasoning_effort", "timeout_seconds")
KNOWN_TRIGGERS = {"caller_disabled", "caller_reported_hard_stall", "caller_panel_once",
                  "soft_stall_long_tool_loop", "soft_stall_already_intervened",
                  "soft_stall_interval_not_reached", "repeated_action_observation",
                  "result_cycle", "repeated_result_cycle", "no_structural_stall", "explicit_solo_model"}


def new_id():
    # Do not consume the runtime's uuid4 or random-policy stream.
    return str(UUID(bytes=secrets.token_bytes(16), version=4))


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def config_fields(body):
    result = {key: body[key] for key in SAMPLING
              if key in body and (numeric(body[key]) or
                  (key == "reasoning_effort" and isinstance(body[key], str) and body[key] in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}))}
    template = body.get("chat_template_kwargs")
    if isinstance(template, Mapping):
        result["chat_template_kwargs"] = {
            key: value for key, value in template.items()
            if (key == "enable_thinking" and isinstance(value, bool)) or
               (key in {"reasoning_effort", "reasoning_strength"} and isinstance(value, str)
                and value in {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
        }
    return result


def usage_fields(payload):
    source = payload.get("usage") if isinstance(payload, Mapping) else None
    source = source if isinstance(source, Mapping) else {}
    return {key: value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
            for value in (source.get(key),)}


def response_fields(payload):
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    message = choice.get("message")
    message = message if isinstance(message, Mapping) else {}
    finish = choice.get("finish_reason")
    return message, finish if isinstance(finish, str) and finish in {"stop", "length", "tool_calls", "content_filter", "max_tokens"} else None


def history_features(messages):
    roles = Counter(m.get("role") for m in messages if isinstance(m, Mapping))
    calls = [c for m in messages if isinstance(m, Mapping) for c in (m.get("tool_calls") or []) if isinstance(c, Mapping)]
    call_ids = {c.get("id") for c in calls if isinstance(c.get("id"), str)}
    matched = sum(m.get("role") == "tool" and m.get("tool_call_id") in call_ids
                  for m in messages if isinstance(m, Mapping))
    # Counts only, never persist contents, names, arguments, or content hashes.
    return {"message_count": len(messages), "user_message_count": roles["user"],
            "tool_calls_observed": len(calls), "tool_results_observed": roles["tool"],
            "matched_tool_results": matched,
            "context_content_chars": sum(len(m.get("content", "")) for m in messages
                                         if isinstance(m, Mapping) and isinstance(m.get("content"), str))}


def action_for(members, features, *, version, applicable=True):
    selected = tuple(a for a in ("D16", "D9", "D13") if a in members)
    name = next(name for name, actors in ACTIONS.items() if actors == selected)
    profiles = features["model_configuration"]["auxiliary_profiles"]
    return Action(name=name, members=list(selected),
                  topology="parallel_consultation" if selected else "none",
                  auxiliary_seconds=features["auxiliary_budget_seconds"] if selected else 0,
                  max_tokens_by_actor={a: profiles[a].get("max_tokens") for a in selected},
                  policy_version=version, applicable=applicable,
                  conditions=(["predecision_observations_only", "no_execution", "untrained"]
                              if version == "coverage_cycle_v1_untrained" else ["inherited_selection_not_completion"]))


def fixed_shadow_policy(features):
    """Coverage enumeration, NOT learned value prediction or a quality router."""
    eligible = features["collaboration_allowed"] and set(features["model_configuration"]["experts"]) == {"D16", "D9", "D13"}
    index = (features["tool_calls_observed"] + features["prior_completed_requests"]) % len(ACTIONS)
    members = list(ACTIONS.values())[index] if eligible else ()
    members = [a for a in members if features["model_configuration"]["auxiliary_profiles"][a].get("enabled", True)]
    return action_for(members, features, version="coverage_cycle_v1_untrained", applicable=eligible)


class CoordinationObserver:
    def __init__(self, mode="off", path=None):
        if mode not in {"off", "shadow"}:
            raise ValueError("coordination mode must be off or shadow; on has no validated policy")
        self.mode = mode
        self.path = Path(path) if path else None
        if mode == "shadow" and self.path is None:
            raise ValueError("shadow requires an event log path")
        self.session_id = new_id() if mode == "shadow" else None
        self.histories = {}
        self.errors = 0

    def begin(self, orchestrator, body, identity, managed):
        return RequestObservation(self, orchestrator, body, identity, managed)

    def flush(self, events):
        try:
            if not events:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            data = "".join(json.dumps(e, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n" for e in events).encode()
            fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                if os.write(fd, data) != len(data):
                    raise OSError("incomplete observational append")
            finally:
                os.close(fd)
        except Exception:
            self.errors += 1


_VIEW_MODES = {"candidate_packet", "full_history", "static_shards"}
_VIEW_ACTORS = ("D16", "D9")  # the only experts an expert-context view is sent to
_VIEW_ACTOR_COUNTS = ("raw_ref_count", "summarized_ref_count", "omitted_ref_count",
                      "truncated_ref_count", "packet_chars")


def context_view_fields(summary):
    """Allowlisted v0.10.1.1 expert-view summary: modes, versions and counts only."""
    if not isinstance(summary, Mapping):
        return None
    def bounded(value):
        return value if isinstance(value, str) and len(value) <= 64 and value.replace("_", "").replace("-", "").replace(".", "").isalnum() else None
    def count(value):
        return value if type(value) is int and value >= 0 else None
    actors = {}
    for actor, item in (summary.get("actors") or {}).items():
        if actor in _VIEW_ACTORS and isinstance(item, Mapping):
            actors[actor] = {**{k: count(item.get(k)) for k in _VIEW_ACTOR_COUNTS},
                             "shard_count": len(item.get("shard_ids") or []),
                             "shard_versions": sorted(v for v in (item.get("shard_versions") or {}).values()
                                                      if bounded(v))}
    mode = summary.get("mode")
    requested = summary.get("requested_mode")
    return {"mode": mode if mode in _VIEW_MODES else None,
            "requested_mode": requested if requested in _VIEW_MODES else None,
            "view_version": bounded(summary.get("view_version")),
            "shard_version": bounded(summary.get("shard_version")),
            "assignment_source": summary.get("assignment_source") if summary.get("assignment_source") in {"source_profile", "controller_point"} else None,
            "fallback": summary.get("fallback_error") is not None,
            "ledger_tool_exchanges": count(summary.get("ledger_tool_exchanges")),
            "ledger_error_signal_exchanges": count(summary.get("ledger_error_signal_exchanges")),
            "actors": actors}


class RequestObservation:
    def __init__(self, owner, orchestrator, body, identity, managed):
        self.owner = owner
        self.request_id, self.decision_id = new_id(), new_id()
        metadata = body.get("metadata") or {}
        source = metadata.get("collective_scope")
        self.scope_kind = "request_only"
        self.run_id = owner.session_id
        self.trial_id = self.attempt_id = self.task_id = self.request_id
        if isinstance(source, Mapping) and identity.source in {"metadata.task_id", "metadata.instance_id"}:
            try:
                self.run_id, self.trial_id, self.attempt_id = (str(UUID(source[k])) for k in ("run_id", "trial_id", "attempt_id"))
                self.task_id = str(uuid5(UUID(self.attempt_id), identity.external_task_id))
                self.scope_kind = "attempt"
            except (ValueError, TypeError, KeyError, AttributeError):
                self.run_id = owner.session_id
                self.trial_id = self.attempt_id = self.task_id = self.request_id
        self.key = (self.run_id, self.trial_id, self.attempt_id, self.task_id)
        self.events, self.calls = [], []
        self.closed = False
        self.collaboration_id = None
        self.started = time.monotonic()
        self.trace_ref = None
        self.next_advice = False
        self.actual = None
        self.features = history_features(body.get("messages") or [])
        prior = owner.histories.get(self.key, {}) if self.scope_kind == "attempt" else {}
        self.features.update(
            prior_completed_requests=prior.get("requests", 0),
            prior_collaboration_events=prior.get("collaborations", 0),
            prior_expert_completions=dict(prior.get("experts", {})),
            prior_reported_completion_tokens=prior.get("tokens"),
            prior_calls_missing_usage=prior.get("missing_usage", 0),
            prior_model_errors=prior.get("model_errors", 0),
            prior_length_responses=prior.get("length", 0),
            history_scope="process_local_completed_requests" if self.scope_kind == "attempt" else "request_only_no_linkage",
            execution_phase="tool_continuation" if self.features["tool_results_observed"] else "request_without_tool_observations",
            collaboration_allowed=bool(managed and (metadata.get("moa") or {}).get("enabled") is not False),
            auxiliary_budget_seconds=orchestrator.analyst_deadline_seconds,
            remaining_task_budget_seconds=None,
        )
        profiles = (orchestrator.proposal_review_profiles.get("reviewers", {})
                    if orchestrator.panel_strategy == "proposal_review" else orchestrator.solver_profiles)
        self.features["model_configuration"] = {
            "executor": orchestrator.executor.model,
            "experts": {a: ep.model for a, ep in orchestrator.analysts.items()},
            "executor_token_cap": orchestrator.executor_max_tokens,
            "executor_timeout_seconds": orchestrator.executor_timeout_seconds,
            "request_sampling": config_fields(body),
            "panel_strategy": orchestrator.panel_strategy,
            "memo_profile": config_fields(orchestrator.proposal_review_profiles.get("proposal", {})),
            "auxiliary_profiles": {a: {**config_fields(profiles.get(a, {})),
                                       "enabled": profiles.get(a, {}).get("enabled", True) is not False}
                                   for a in orchestrator.analysts},
        }

    def emit(self, kind, data):
        if self.closed:
            return
        self.events.append({"schema_version": EVENT_SCHEMA, "event_type": kind, "event_id": new_id(),
                            "observer_session_id": self.owner.session_id, "run_id": self.run_id,
                            "trial_id": self.trial_id, "attempt_id": self.attempt_id, "task_id": self.task_id,
                            "request_id": self.request_id, "decision_id": self.decision_id,
                            "collaboration_id": self.collaboration_id, "scope_kind": self.scope_kind,
                            "sequence": len(self.events) + 1, "observed_at_ns": time.time_ns(),
                            "evidence_kind": "observational", "data": deepcopy(data)})

    def decision(self, *, stall, requested_mode, initial, always, checkpoint, effective_count, remaining_seconds):
        attempting = initial or always or stall.admitted
        if attempting:
            self.collaboration_id = new_id()
        self.features.update(
            trigger_reason="initial_panel" if initial else "always" if always else (stall.reason if stall.reason in KNOWN_TRIGGERS else "custom_trigger_redacted"),
            requested_mode=requested_mode, stall_observed=bool(stall.admitted),
            compact_reused=checkpoint.get("status") == "checkpoint_reused",
            compact_status=checkpoint.get("status", "not_needed"),
            effective_message_count=effective_count,
            remaining_event_seconds=max(0.0, remaining_seconds),
        )
        self.features = DecisionState.model_validate(self.features).model_dump(mode="json")
        self.emit("decision_state", {"features": self.features,
                                    "source": "predecision_observations_not_environment_inference"})
        action = fixed_shadow_policy(self.features)
        self.emit("shadow_action", {"action": action.model_dump(mode="json"), "executed": False})

    def begin_call(self, actor, purpose, config=None, dispatched=True):
        if self.closed:
            return None
        call = {"call_id": new_id(), "actor": actor, "purpose": purpose, "status": "pending",
                "http_status": None, "finish_reason": None, "dispatched": dispatched,
                "usage": usage_fields({}), "elapsed_seconds": None,
                "configuration": config_fields(config or {}), "advice_in_request": False,
                "_started": time.monotonic(), "_ended": False}
        self.calls.append(call)
        return call

    def end_call(self, call, *, status="returned", http_status=None, payload=None):
        if self.closed or call is None or call["_ended"]:
            return
        call.update(status=status, http_status=http_status,
                    elapsed_seconds=max(0.0, time.monotonic() - call["_started"]), _ended=True)
        if payload is not None:
            for key, value in usage_fields(payload).items():
                if value is not None:
                    call["usage"][key] = value
            call["finish_reason"] = response_fields(payload)[1]

    def actual_action(self, *, direct, reviewing, admitted, reused, guidance, analyst, collective):
        attempted = bool(direct or admitted)
        profiles = self.features["model_configuration"]["auxiliary_profiles"]
        requested = [a for a in profiles if (profiles[a]["enabled"] or (not direct and not reviewing))] if attempted and not reused else []
        dispatched = sorted({c["actor"] for c in self.calls if c["dispatched"] and c["purpose"] in {"review", "solver", "legacy_analyst"}})
        self.actual = {"route": "proposal_review" if reviewing and attempted else "legacy_direct" if direct else "legacy_reactive" if admitted else "executor_only",
                       "requested_members": requested, "dispatched_members": dispatched,
                       "collaboration_attempted": attempted, "reused": bool(reused),
                       "guidance_available": bool(guidance), "delivered": None,
                       "selection_reason": self.features.get("trigger_reason"),
                       "assignment_kind": "inherited_policy_observational", "assignment_probability": None}
        if set(profiles) == {"D16", "D9", "D13"}:
            self.actual["selected_action"] = action_for(requested, self.features, version="inherited_v0948").model_dump(mode="json")
        detail = collective if direct else analyst.get("review", {})
        view = context_view_fields(detail.get("expert_context") if isinstance(detail, Mapping) else None)
        if view is not None:
            # The view is built for D16/D9 only; it is delivered only if one was dispatched.
            # Without such a call (e.g. a Memo-only arm) no view mode is claimed.
            delivered = sorted(a for a in dispatched if a in _VIEW_ACTORS)
            self.actual["context_view"] = {**{k: v for k, v in view.items() if k != "actors"},
                                           "delivered_to": delivered}
            if not delivered:
                self.actual["context_view"]["mode"] = None
        self.emit("actual_action", self.actual)
        candidates = detail.get("candidates", []) if isinstance(detail, Mapping) else []
        by_actor = {c.get("actor"): c for c in candidates if isinstance(c, Mapping)}
        for actor in dispatched:
            candidate = by_actor.get(actor, {})
            spans = [c for c in self.calls if c["actor"] == actor and c["purpose"] in {"review", "solver", "legacy_analyst"}]
            for span in spans:
                if not span["_ended"]:
                    self.end_call(span, status="timeout" if candidate.get("status") == "timeout" else "unfinished_at_auxiliary_return")
            status = candidate.get("status")
            self.emit("expert_completion", {"actor": actor, "candidate_status": status or "transport_only",
                "has_candidate": (status == "ok" and candidate.get("content_chars", 0) > 0) if status else None,
                "finish_reason": candidate.get("finish_reason") if isinstance(candidate.get("finish_reason"), str) and candidate.get("finish_reason") in {"stop", "length", "tool_calls", "max_tokens", "content_filter"} else None,
                "evidence_ref": {"call_ids": [c["call_id"] for c in spans]},
                **({"context_view": view["actors"].get(actor)} if view is not None and actor in view["actors"] else {}),
                "new_information": None, "adopted": None})

    def final_executor(self, result):
        message, finish = response_fields(result.payload)
        calls = message.get("tool_calls") or []
        self.emit("executor_action", {"http_status": result.status_code, "finish_reason": finish,
            "tool_call_count": len(calls), "text_chars": len(message.get("content") or "") if isinstance(message.get("content"), str) else 0,
            "tool_name_refs": [str(uuid5(UUID(self.attempt_id), str((c.get("function") or {}).get("name", "")))) for c in calls if isinstance(c, Mapping)],
            "advice_in_request": any(c["advice_in_request"] for c in self.calls),
            "task_success_inferred": False})

    def close(self, status):
        if self.closed:
            return
        for call in self.calls:
            self.end_call(call, status="cancelled" if status == "cancelled" else "unfinished_at_request_end")
        calls = [{k: v for k, v in c.items() if not k.startswith("_")} for c in self.calls if c["dispatched"]]
        def subtotal(key):
            values = [c["usage"][key] for c in calls if c["usage"][key] is not None]
            return sum(values) if values else None
        missing = sum(any(v is None for v in c["usage"].values()) for c in calls)
        self.emit("resource_cost", {"model_calls": calls, "model_call_count": len(calls),
            "reported_prompt_tokens": subtotal("prompt_tokens"), "reported_completion_tokens": subtotal("completion_tokens"),
            "reported_total_tokens": subtotal("total_tokens"), "calls_missing_usage": missing,
            "request_wall_seconds": max(0.0, time.monotonic() - self.started),
            "sum_model_call_seconds": sum(c["elapsed_seconds"] or 0 for c in calls),
            "gpu_seconds": None, "monetary_cost": None})
        self.emit("request_end", {"status": status, "trace_ref": self.trace_ref,
                                  "observation_errors": self.owner.errors})
        if self.scope_kind == "attempt":
            prior = self.owner.histories.setdefault(self.key, {"requests": 0, "collaborations": 0, "experts": {}, "tokens": None, "missing_usage": 0, "model_errors": 0, "length": 0})
            prior["requests"] += int(status == "returned")
            prior["collaborations"] += int(bool(self.actual and self.actual["collaboration_attempted"]))
            for event in self.events:
                if event["event_type"] == "expert_completion" and event["data"]["has_candidate"] is True:
                    actor = event["data"]["actor"]
                    prior["experts"][actor] = prior["experts"].get(actor, 0) + 1
            if subtotal("completion_tokens") is not None:
                prior["tokens"] = (prior["tokens"] or 0) + subtotal("completion_tokens")
            prior["missing_usage"] += missing
            prior["model_errors"] += sum(c["status"] != "returned" or (c["http_status"] or 0) >= 400 for c in calls)
            prior["length"] += sum(c["finish_reason"] == "length" for c in calls)
        self.closed = True
        self.owner.flush(self.events)


def safely(method, *args, **kwargs):
    ctx = CURRENT.get()
    if ctx is None or ctx.closed:
        return None
    try:
        return getattr(ctx, method)(*args, **kwargs)
    except Exception:
        ctx.owner.errors += 1
        return None


def observe_request(function):
    @wraps(function)
    async def wrapped(self, body, *, identity, public_model, managed, stream_sink=None):
        observer = getattr(self, "coordination_observer", None)
        if observer is None or observer.mode == "off":
            return await function(self, body, identity=identity, public_model=public_model, managed=managed, stream_sink=stream_sink)
        try:
            ctx = observer.begin(self, body, identity, managed)
        except Exception:
            observer.errors += 1
            return await function(self, body, identity=identity, public_model=public_model, managed=managed, stream_sink=stream_sink)
        token = CURRENT.set(ctx)
        status = "error"
        try:
            result = await function(self, body, identity=identity, public_model=public_model, managed=managed, stream_sink=stream_sink)
            safely("final_executor", result)
            status = "returned"
            return result
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        finally:
            try:
                safely("close", status)
            finally:
                ctx.closed = True
                CURRENT.reset(token)
    return wrapped


def observe_executor(function):
    @wraps(function)
    async def wrapped(self, body, messages, *, public_model, stream_sink=None):
        if CURRENT.get() is None:
            return await function(self, body, messages, public_model=public_model, stream_sink=stream_sink)
        call = safely("begin_call", "D12", "executor", dispatched=False)
        token = CURRENT_CALL.set(call)
        try:
            status, payload = await function(self, body, messages, public_model=public_model, stream_sink=stream_sink)
            safely("end_call", call, http_status=status, payload=payload)
            return status, payload
        except BaseException as exc:
            safely("end_call", call, status="cancelled" if isinstance(exc, asyncio.CancelledError) else "error")
            raise
        finally:
            CURRENT_CALL.reset(token)
    return wrapped


def executor_dispatch(upstream):
    ctx, call = CURRENT.get(), CURRENT_CALL.get()
    if ctx is not None and not ctx.closed and call is not None:
        try:
            call.update(dispatched=True, configuration=config_fields(upstream), advice_in_request=ctx.next_advice)
            ctx.next_advice = False
        except Exception:
            ctx.owner.errors += 1


def stream_usage(chunk):
    ctx, call = CURRENT.get(), CURRENT_CALL.get()
    if ctx is not None and not ctx.closed and call is not None:
        try:
            for key, value in usage_fields(chunk).items():
                if value is not None:
                    call["usage"][key] = value
        except Exception:
            ctx.owner.errors += 1


def advice_delivery(enabled):
    ctx = CURRENT.get()
    if ctx is not None and not ctx.closed:
        ctx.next_advice = bool(enabled)


def trace_file_offset(handle):
    ctx = CURRENT.get()
    if ctx is not None and not ctx.closed:
        try:
            return handle.tell()
        except Exception:
            ctx.owner.errors += 1
    return None


def trace_position(offset):
    ctx = CURRENT.get()
    if ctx is not None and not ctx.closed and offset is not None:
        ctx.trace_ref = {"stream_id": ctx.owner.session_id, "byte_offset": offset}


async def observed_post(client, *args, actor, purpose, **kwargs):
    if CURRENT.get() is None:
        return await client.post(*args, **kwargs)
    call = safely("begin_call", actor, purpose, kwargs.get("json"))
    try:
        response = await client.post(*args, **kwargs)
        try:
            payload = response.json()
        except Exception:
            payload = None
        safely("end_call", call, http_status=response.status_code, payload=payload)
        return response
    except BaseException as exc:
        safely("end_call", call, status="cancelled" if isinstance(exc, asyncio.CancelledError) else "error")
        raise
