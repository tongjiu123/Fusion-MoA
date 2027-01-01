"""Offline, observational-only linkage of events to explicit external feedback.

No model client or runtime module is imported. Exported rows contain only opaque
identifiers, bounded structural summaries, and validated external feedback.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Iterable

from .contracts import ACTIONS, Event, Feedback


DISCLAIMER = (
    "Observational only: no causal effects, counterfactual rewards, or policy "
    "training. Request-only observations are not task-success samples. "
    "Token totals are reported known subtotals, not estimates of missing usage."
)
ACTORS = ("D12", "D16", "D9", "D13")
STATUSES = ("completed", "returned", "error", "cancelled", "timeout", "not_run",
            "unfinished_at_auxiliary_return", "unfinished_at_request_end")
ROUTES = ("proposal_review", "legacy_direct", "legacy_reactive", "executor_only")
NUMERIC_FEATURES = (
    "message_count", "user_message_count", "tool_calls_observed", "tool_results_observed",
    "matched_tool_results", "context_content_chars", "prior_completed_requests",
    "prior_collaboration_events", "prior_reported_completion_tokens", "prior_calls_missing_usage",
    "prior_model_errors", "prior_length_responses", "effective_message_count",
    "auxiliary_budget_seconds", "remaining_event_seconds",
)
BOOL_FEATURES = ("collaboration_allowed", "stall_observed", "compact_reused")
CATEGORICAL_FEATURES = {
    "execution_phase": ("tool_continuation", "request_without_tool_observations"),
    "requested_mode": ("auto", "panel_once", "always", "initial_panel"),
    "history_scope": ("process_local_completed_requests", "request_only_no_linkage"),
}
SCOPE_FIELDS = ("run_id", "trial_id", "attempt_id")
FEEDBACK_FIELDS = (
    "feedback_id", "source_kind", "source_ref", "score_status", "outcome",
    "reward", "termination",
)


class OfflineValidationError(ValueError):
    """An actionable error that never includes input payloads or file paths."""


class _Records(list):
    def __init__(self, records=(), lines=()):
        super().__init__(records)
        self.lines = list(lines)


def _reject_constant(_value):
    raise ValueError("non-finite JSON number")


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _validate(records: Iterable[dict], kind: str) -> _Records:
    model = Event if kind == "events" else Feedback
    id_field = "event_id" if kind == "events" else "feedback_id"
    result = _Records()
    seen = {}
    original_lines = getattr(records, "lines", None)
    for index, raw in enumerate(records, 1):
        line = original_lines[index - 1] if original_lines is not None else index
        try:
            # Reject non-JSON/non-finite values even within unexported data.
            _canonical(raw)
            record = model.model_validate(raw).model_dump(mode="json")
            canonical = _canonical(record)
        except (ValueError, TypeError, OverflowError):
            raise OfflineValidationError(
                f"{kind} line {line}: invalid envelope; check required fields, "
                "UUID identifiers, allowed values, and finite JSON numbers"
            ) from None
        prior = seen.get(record[id_field])
        if prior is not None:
            if canonical != prior[0]:
                raise OfflineValidationError(
                    f"{kind} line {line}: conflicting {id_field}; first seen at "
                    f"line {prior[1]}. Give distinct observations distinct IDs"
                )
            continue
        seen[record[id_field]] = (canonical, line)
        result.append(record)
        result.lines.append(line)
    return result


def _load(path: str | Path, kind: str) -> _Records:
    records = _Records()
    try:
        with Path(path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(
                        line, parse_constant=_reject_constant, object_pairs_hook=_unique_keys
                    )
                except (ValueError, TypeError):
                    raise OfflineValidationError(
                        f"{kind} line {line_number}: invalid JSON object; "
                        "check syntax, duplicate keys, and finite numbers"
                    ) from None
                records.append(record)
                records.lines.append(line_number)
    except (OSError, UnicodeError):
        raise OfflineValidationError(f"cannot read {kind} input as UTF-8 JSONL") from None
    return _validate(records, kind)


def load_events(path: str | Path) -> list[dict]:
    """Validate and deduplicate an event JSONL input, retaining source lines."""
    return _load(path, "events")


def load_feedback(path: str | Path) -> list[dict]:
    """Import only explicitly supplied external feedback; never infer outcomes."""
    return _load(path, "feedback")


def _scope(record):
    return tuple(record[field] for field in SCOPE_FIELDS)


def _number(value, *, integer=False):
    return (
        not isinstance(value, bool)
        and isinstance(value, int if integer else (int, float))
        and value >= 0
        and (isinstance(value, int) or math.isfinite(value))
    )


def _bounded(value, choices):
    return value if isinstance(value, str) and value in choices else "unknown"


def _summarize(events):
    event_types = Counter()
    shadow_actions = Counter()
    request_statuses = Counter()
    actual_routes = Counter()
    actual_flags = {field: {"yes": 0, "no": 0, "unknown": 0}
                    for field in ("collaboration_attempted", "delivered", "reused")}
    executor_advice = {"yes": 0, "no": 0, "unknown": 0}
    dispatches = Counter()
    candidates = {"available": 0, "unavailable": 0, "unknown": 0}
    candidate_actors = {}
    tokens = {
        "resource_reports": 0, "prompt_known_subtotal": 0,
        "completion_known_subtotal": 0, "total_known_subtotal": 0,
        "prompt_reports_missing": 0, "completion_reports_missing": 0,
        "total_reports_missing": 0, "calls_missing_usage_reported": 0,
        "calls_missing_usage_reports_missing": 0,
        "request_wall_seconds_known_subtotal": 0,
        "request_wall_reports_missing": 0, "model_calls_reported": 0,
        "model_call_status_counts": {},
    }
    call_statuses = Counter()
    resource_requests = set()
    missing_dispatch = 0
    for event in events:
        kind, data = event["event_type"], event["data"]
        event_types[kind] += 1
        if kind == "shadow_action":
            action = data.get("action")
            name = action.get("name") if isinstance(action, dict) else action
            shadow_actions[_bounded(name, ACTIONS)] += 1
        elif kind == "actual_action":
            actual_routes[_bounded(data.get("route"), ROUTES)] += 1
            for field, counts in actual_flags.items():
                value = data.get(field)
                counts["yes" if value is True else "no" if value is False else "unknown"] += 1
            members = data.get("dispatched_members")
            if isinstance(members, list):
                # Dispatch is observed execution, not availability or success.
                dispatches.update(actor for actor in ACTORS if actor in members)
            else:
                missing_dispatch += 1
        elif kind == "expert_completion":
            available = data.get("has_candidate")
            status = "available" if available is True else (
                "unavailable" if available is False else "unknown"
            )
            candidates[status] += 1
            actor = _bounded(data.get("actor"), ACTORS)
            candidate_actors.setdefault(actor, {key: 0 for key in candidates})[status] += 1
        elif kind == "request_end":
            request_statuses[_bounded(data.get("status"), ("returned", "cancelled", "error"))] += 1
        elif kind == "executor_action":
            value = data.get("advice_in_request")
            executor_advice["yes" if value is True else "no" if value is False else "unknown"] += 1
        elif kind == "resource_cost":
            resource_requests.add(event["request_id"])
            tokens["resource_reports"] += 1
            for field, label in (("reported_prompt_tokens", "prompt"),
                                 ("reported_completion_tokens", "completion"),
                                 ("reported_total_tokens", "total")):
                value = data.get(field)
                if _number(value, integer=True):
                    tokens[f"{label}_known_subtotal"] += value
                else:
                    tokens[f"{label}_reports_missing"] += 1
            missing = data.get("calls_missing_usage")
            if _number(missing, integer=True):
                tokens["calls_missing_usage_reported"] += missing
            else:
                tokens["calls_missing_usage_reports_missing"] += 1
            wall = data.get("request_wall_seconds")
            if _number(wall):
                tokens["request_wall_seconds_known_subtotal"] += wall
            else:
                tokens["request_wall_reports_missing"] += 1
            calls = data.get("model_calls")
            if isinstance(calls, list):
                tokens["model_calls_reported"] += len(calls)
                call_statuses.update(
                    _bounded(call.get("status") if isinstance(call, dict) else None, STATUSES)
                    for call in calls
                )
    tokens["model_call_status_counts"] = dict(sorted(call_statuses.items()))
    tokens["requests_without_resource_report"] = len(
        {event["request_id"] for event in events} - resource_requests
    )
    return {
        "event_count": len(events), "event_type_counts": dict(sorted(event_types.items())),
        "shadow_action_counts": dict(sorted(shadow_actions.items())),
        "actual_route_counts": dict(sorted(actual_routes.items())),
        "actual_action_flags": actual_flags,
        "executor_advice_in_request_counts": executor_advice,
        "request_end_status_counts": dict(sorted(request_statuses.items())),
        "expert_dispatch_count": sum(dispatches.values()),
        "expert_dispatch_by_actor": dict(sorted(dispatches.items())),
        "actual_actions_missing_dispatch_members": missing_dispatch,
        "candidate_availability": candidates,
        "candidate_availability_by_actor": dict(sorted(candidate_actors.items())),
        "resources": tokens,
    }


def _feedback_view(record=None):
    if record is not None:
        return {field: record[field] for field in FEEDBACK_FIELDS}
    return {
        "feedback_id": None, "source_kind": None, "source_ref": None,
        "score_status": "missing", "outcome": None, "reward": None,
        "termination": "unknown",
    }


def _decision_view(decision, events):
    ordered = sorted(events, key=lambda event: event["sequence"])
    state = next((event for event in ordered if event["event_type"] == "decision_state"), None)
    raw_features = state["data"].get("features") if state else None
    features = {}
    if isinstance(raw_features, dict):
        for key in NUMERIC_FEATURES:
            if key in raw_features:
                value = raw_features[key]
                features[key] = value if _number(value) else None
        for key in BOOL_FEATURES:
            if key in raw_features:
                value = raw_features[key]
                features[key] = value if isinstance(value, bool) else None
        for key, choices in CATEGORICAL_FEATURES.items():
            if key in raw_features:
                features[key] = _bounded(raw_features[key], choices)
    shadows, routes = set(), set()
    for event in ordered:
        if event["event_type"] == "shadow_action":
            action = event["data"].get("action")
            shadows.add(_bounded(action.get("name") if isinstance(action, dict) else action, ACTIONS))
        elif event["event_type"] == "actual_action":
            routes.add(_bounded(event["data"].get("route"), ROUTES))
    return {
        "decision_id": decision, "request_id": ordered[0]["request_id"],
        "event_count": len(events), "first_sequence": ordered[0]["sequence"],
        "last_sequence": ordered[-1]["sequence"],
        "decision_state_event_id": state["event_id"] if state else None,
        "predecision_features": features,
        "shadow_action_names": sorted(shadows), "actual_routes": sorted(routes),
    }


def _observation_row(events, include_decisions):
    first = events[0]
    requests = sorted({event["request_id"] for event in events})
    decisions = sorted({event["decision_id"] for event in events})
    row = {field: first[field] for field in (*SCOPE_FIELDS, "task_id", "scope_kind")}
    row.update({
        "request_ids": requests,
        "observer_session_ids": sorted({event["observer_session_id"] for event in events}),
        "request_count": len(requests), "decision_count": len(decisions),
        "statistics": _summarize(events),
    })
    if include_decisions:
        grouped = {}
        for event in events:
            grouped.setdefault(event["decision_id"], []).append(event)
        row["decision_references"] = [
            _decision_view(decision, group)
            for decision, group in sorted(grouped.items())
        ]
    return row


def build_dataset(events: Iterable[dict], feedback: Iterable[dict] = (), *,
                  include_decisions: bool = False) -> dict:
    """Link one outcome per explicit attempt, never by task or decision alone."""
    events = _validate(events, "events")
    feedback = _validate(feedback, "feedback")
    requests, decisions, sequences, scope_tasks, resource_requests = {}, {}, {}, {}, {}
    attempts, request_only = {}, {}
    for event, line in zip(events, events.lines):
        scope = _scope(event)
        request_id = event["request_id"]
        identity = (*scope, event["task_id"], event["scope_kind"], event["observer_session_id"])
        prior_request = requests.setdefault(request_id, (identity, line))
        if prior_request[0] != identity:
            raise OfflineValidationError(
                f"events line {line}: request identity changes scope, task, or session; "
                f"first seen at line {prior_request[1]}. Use distinct request IDs"
            )
        prior_decision = decisions.setdefault(event["decision_id"], (request_id, line))
        if prior_decision[0] != request_id:
            raise OfflineValidationError(
                f"events line {line}: decision belongs to multiple requests; "
                f"first seen at line {prior_decision[1]}. Use distinct decision IDs"
            )
        sequence_key = (request_id, event["sequence"])
        if sequence_key in sequences:
            raise OfflineValidationError(
                f"events line {line}: request sequence collision with line "
                f"{sequences[sequence_key]}. Use unique sequences per request"
            )
        sequences[sequence_key] = line
        if event["event_type"] == "resource_cost":
            if request_id in resource_requests:
                raise OfflineValidationError(
                    f"events line {line}: multiple resource_cost events for one request; "
                    f"first seen at line {resource_requests[request_id]}. "
                    "Provide one final cost report, not cumulative snapshots"
                )
            resource_requests[request_id] = line
        prior_task = scope_tasks.setdefault(scope, (event["task_id"], line))
        if prior_task[0] != event["task_id"]:
            raise OfflineValidationError(
                f"events line {line}: ambiguous attempt scope has multiple task IDs; "
                f"first seen at line {prior_task[1]}. Correct explicit attempt scope"
            )
        if event["scope_kind"] == "attempt":
            attempts.setdefault(scope, []).append(event)
        else:
            request_only.setdefault(request_id, []).append(event)

    feedback_by_scope = {}
    for record, line in zip(feedback, feedback.lines):
        scope = _scope(record)
        prior = feedback_by_scope.get(scope)
        if prior is not None:
            # Distinct feedback IDs are distinct provenance, even for equal scores.
            raise OfflineValidationError(
                f"feedback line {line}: multiple feedback records for one attempt; "
                f"first seen at line {prior[1]}. Reconcile externally; no last-write wins"
            )
        feedback_by_scope[scope] = (record, line)

    rows = []
    for scope, group in sorted(attempts.items()):
        row = _observation_row(group, include_decisions)
        linked = feedback_by_scope.get(scope)
        row["feedback"] = _feedback_view(linked[0] if linked else None)
        rows.append(row)
    request_rows = [_observation_row(group, include_decisions)
                    for _, group in sorted(request_only.items())]
    request_scopes = {_scope(row) for row in request_rows}
    unmatched = []
    for scope, (record, _line) in sorted(feedback_by_scope.items()):
        if scope not in attempts:
            unmatched.append({
                **{field: record[field] for field in SCOPE_FIELDS},
                **_feedback_view(record),
                "reason": "request_only_scope" if scope in request_scopes else "no_observed_attempt",
            })
    return {
        "schema_version": "fusion.collective.dataset.v1",
        "evidence_kind": "observational", "interpretation": DISCLAIMER,
        "attempts": rows, "request_only_requests": request_rows,
        "unmatched_feedback": unmatched,
    }


def _merge_counts(target, source):
    for key, value in source.items():
        if isinstance(value, dict):
            _merge_counts(target.setdefault(key, {}), value)
        else:
            target[key] = target.get(key, 0) + value


def analyze_dataset(dataset: dict) -> dict:
    """Descriptive accounting only; scored outcomes are counted once per attempt."""
    attempts = dataset["attempts"]
    request_only = dataset["request_only_requests"]
    statuses = Counter({"scored": 0, "unscored": 0, "missing": 0})
    outcomes = Counter({"pass": 0, "fail": 0, "unspecified": 0})
    terminations = Counter({key: 0 for key in (
        "completed", "censored", "infra_error", "cancelled", "not_run", "unknown"
    )})
    linked_statuses = Counter(statuses)
    linked_terminations = Counter(terminations)
    absent = linked = 0
    reward_sum = 0
    for row in attempts:
        record = row["feedback"]
        statuses[record["score_status"]] += 1
        outcomes[record["outcome"] or "unspecified"] += 1
        terminations[record["termination"]] += 1
        absent += record["feedback_id"] is None
        linked += record["feedback_id"] is not None
        if record["feedback_id"] is not None:
            linked_statuses[record["score_status"]] += 1
            linked_terminations[record["termination"]] += 1
        if record["score_status"] == "scored":
            reward_sum += record["reward"]
    totals = _summarize([])
    attempt_totals = _summarize([])
    request_only_totals = _summarize([])
    for row in attempts:
        _merge_counts(attempt_totals, row["statistics"])
        _merge_counts(totals, row["statistics"])
    for row in request_only:
        _merge_counts(request_only_totals, row["statistics"])
        _merge_counts(totals, row["statistics"])
    return {
        "schema_version": "fusion.collective.report.v1",
        "evidence_kind": "observational", "interpretation": DISCLAIMER,
        "unique_attempts": len(attempts),
        "unique_requests": sum(row["request_count"] for row in attempts + request_only),
        "unique_decisions": sum(row["decision_count"] for row in attempts + request_only),
        "request_only_requests": len(request_only),
        "linked_feedback": linked, "absent_feedback": absent,
        "unmatched_feedback": len(dataset["unmatched_feedback"]),
        "attempt_score_status_counts": dict(statuses),
        "linked_score_status_counts": dict(linked_statuses),
        "attempt_outcome_counts": dict(outcomes),
        "attempt_termination_counts": dict(terminations),
        "linked_termination_counts": dict(linked_terminations),
        "scored_attempt_reward_known_sum": reward_sum,
        "all_observation_statistics": totals,
        "attempt_observation_statistics": attempt_totals,
        "request_only_observation_statistics": request_only_totals,
    }


def export_dataset(events_path: str | Path, feedback_path: str | Path | None,
                   output_dir: str | Path, *, include_decisions: bool = False) -> dict:
    """Write a privacy-allowlisted dataset and analysis; return the analysis."""
    dataset = build_dataset(
        load_events(events_path), load_feedback(feedback_path) if feedback_path else (),
        include_decisions=include_decisions,
    )
    report = analyze_dataset(dataset)
    try:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for filename, value in (("dataset.json", dataset), ("report.json", report)):
            (output / filename).write_text(
                json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    except OSError:
        raise OfflineValidationError("cannot write output JSON files; check destination permissions") from None
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-decisions", action="store_true",
                        help="include allowlisted decision state and references; rewards remain attempt-level")
    args = parser.parse_args(argv)
    try:
        report = export_dataset(args.events, args.feedback, args.output,
                                include_decisions=args.include_decisions)
    except OfflineValidationError as exc:
        parser.error(str(exc))
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
