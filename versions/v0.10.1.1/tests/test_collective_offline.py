"""Synthetic offline-only linkage, accounting, and privacy regression tests."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from uuid import NAMESPACE_URL, uuid5

from collective_research.offline import (
    OfflineValidationError, analyze_dataset, build_dataset, export_dataset,
    load_events, load_feedback,
)


ROOT = Path(__file__).resolve().parents[1]


def uid(name):
    return str(uuid5(NAMESPACE_URL, "synthetic-offline-test/" + name))


def event(kind="decision_state", sequence=1, *, attempt="a", request="r",
          decision="d", session="s", task="task", run="run", trial="trial",
          scope_kind="attempt", data=None):
    return {
        "schema_version": "fusion.collective.event.v1", "event_type": kind,
        "event_id": uid(f"event/{request}/{sequence}"),
        "observer_session_id": uid(session), "run_id": uid(run),
        "trial_id": uid(trial), "attempt_id": uid(attempt), "task_id": uid(task),
        "request_id": uid(request), "decision_id": uid(decision),
        "collaboration_id": None, "scope_kind": scope_kind,
        "sequence": sequence, "observed_at_ns": sequence,
        "evidence_kind": "observational", "data": data or {},
    }


def feedback(*, attempt="a", run="run", trial="trial", status="scored",
             reward=1.0, outcome="pass", termination="completed", ident="feedback"):
    return {
        "schema_version": "fusion.collective.feedback.v1", "feedback_id": uid(ident),
        "run_id": uid(run), "trial_id": uid(trial), "attempt_id": uid(attempt),
        "source_kind": "verifier", "source_ref": uid("external-private-map-ref"),
        "score_status": status, "outcome": outcome, "reward": reward,
        "termination": termination,
    }


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")


class CollectiveOfflineTests(unittest.TestCase):
    def test_continued_attempt_counts_requests_and_decisions_without_replicating_reward(self):
        events = [event(), event("shadow_action", 2, data={"action": {"name": "D16_ONLY"}}),
                  event(request="r2", decision="d2", session="s2"),
                  event("request_end", 2, request="r2", decision="d2", session="s2",
                        data={"status": "returned"})]
        dataset = build_dataset(events, [feedback(reward=0.5)], include_decisions=True)
        self.assertEqual(len(dataset["attempts"]), 1)
        row = dataset["attempts"][0]
        self.assertEqual((row["request_count"], row["decision_count"]), (2, 2))
        self.assertEqual(len(row["observer_session_ids"]), 2)
        self.assertEqual(row["feedback"]["reward"], 0.5)
        for reference in row["decision_references"]:
            self.assertNotIn("reward", reference)
            self.assertNotIn("outcome", reference)
            self.assertNotIn("feedback", reference)
        self.assertEqual(json.dumps(dataset).count('"reward"'), 1)
        report = analyze_dataset(dataset)
        self.assertEqual((report["unique_attempts"], report["unique_requests"],
                          report["unique_decisions"]), (1, 2, 2))
        self.assertEqual(report["scored_attempt_reward_known_sum"], 0.5)
        self.assertEqual(report["attempt_outcome_counts"]["pass"], 1)

    def test_same_task_or_attempt_ids_do_not_cross_run_trial_attempt_boundaries(self):
        events = [event(), event(run="other-run", request="r2", decision="d2"),
                  event(trial="other-trial", request="r3", decision="d3"),
                  event(attempt="other-attempt", request="r4", decision="d4")]
        dataset = build_dataset(events, [feedback()])
        self.assertEqual(len(dataset["attempts"]), 4)
        self.assertEqual(sum(row["feedback"]["score_status"] == "scored"
                             for row in dataset["attempts"]), 1)
        self.assertEqual(analyze_dataset(dataset)["absent_feedback"], 3)

    def test_multiple_tasks_in_same_scope_are_rejected_not_merged(self):
        with self.assertRaisesRegex(OfflineValidationError, "line 2: ambiguous attempt"):
            build_dataset([event(), event(task="other-task", request="r2", decision="d2")])

    def test_request_identity_and_decision_identity_cannot_change(self):
        for changed in (event(sequence=2, attempt="other"), event(sequence=2, session="other"),
                        event(sequence=2, scope_kind="request_only")):
            with self.assertRaisesRegex(OfflineValidationError, "request identity changes"):
                build_dataset([event(), changed])
        with self.assertRaisesRegex(OfflineValidationError, "decision belongs to multiple requests"):
            build_dataset([event(), event(request="r2")])

    def test_event_order_and_identical_duplicates_do_not_change_dataset(self):
        events = [event(), event("actual_action", 2, data={"dispatched_members": ["D16"]}),
                  event("request_end", 3, data={"status": "returned"})]
        reference = build_dataset(events, [feedback()], include_decisions=True)
        reversed_input = list(reversed(events)) + [copy.deepcopy(events[1])]
        self.assertEqual(build_dataset(reversed_input, [feedback(), feedback()],
                                       include_decisions=True), reference)

    def test_sequence_collision_has_safe_actionable_diagnostic(self):
        changed = event("actual_action", data={"private": "NEVER_SHOW_THIS"})
        changed["event_id"] = uid("different-event")
        with self.assertRaisesRegex(OfflineValidationError, "sequence collision with line 1") as cm:
            build_dataset([event(), changed])
        self.assertNotIn("NEVER_SHOW_THIS", str(cm.exception))

    def test_event_id_conflict_reports_actual_jsonl_line_without_contents(self):
        first = event(data={"private": "NEVER_SHOW_THIS"})
        changed = copy.deepcopy(first)
        changed["data"]["private"] = "OR_THIS"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "private-source-name.jsonl"
            path.write_text("\n" + json.dumps(first) + "\n\n" + json.dumps(changed) + "\n")
            with self.assertRaisesRegex(OfflineValidationError, "line 4: conflicting event_id.*line 2") as cm:
                load_events(path)
        for secret in ("NEVER_SHOW_THIS", "OR_THIS", "private-source-name", temp):
            self.assertNotIn(secret, str(cm.exception))

    def test_feedback_duplicates_dedupe_but_conflicts_are_never_last_write_wins(self):
        first = feedback()
        self.assertEqual(analyze_dataset(build_dataset([event()], [first, first]))["linked_feedback"], 1)
        changed = feedback(reward=0.0, outcome="fail")
        with self.assertRaisesRegex(OfflineValidationError, "conflicting feedback_id"):
            build_dataset([event()], [first, changed])
        for changed in (feedback(ident="feedback2"),
                        feedback(ident="feedback2", reward=0, outcome="fail")):
            with self.assertRaisesRegex(OfflineValidationError, "multiple feedback records for one attempt"):
                build_dataset([event()], [first, changed])

    def test_missing_feedback_is_null_and_returned_is_not_external_success(self):
        dataset = build_dataset([event("request_end", data={"status": "returned", "reward": 1,
                                                                  "outcome": "pass"})])
        record = dataset["attempts"][0]["feedback"]
        self.assertEqual(record["score_status"], "missing")
        self.assertIsNone(record["reward"])
        self.assertIsNone(record["outcome"])
        self.assertEqual(record["termination"], "unknown")
        report = analyze_dataset(dataset)
        self.assertEqual(report["attempt_outcome_counts"]["pass"], 0)
        self.assertEqual(report["attempt_score_status_counts"]["missing"], 1)
        self.assertEqual(report["linked_score_status_counts"]["missing"], 0)
        self.assertEqual(report["absent_feedback"], 1)

    def test_score_outcome_and_termination_are_orthogonal(self):
        cases = [
            dict(status="scored", reward=0, outcome="fail", termination="completed"),
            dict(status="scored", reward=0.8, outcome=None, termination="censored"),
            dict(status="unscored", reward=None, outcome=None, termination="infra_error"),
            dict(status="missing", reward=None, outcome=None, termination="cancelled"),
            dict(status="unscored", reward=None, outcome="fail", termination="not_run"),
        ]
        events, records = [], []
        for index, case in enumerate(cases):
            key = str(index)
            events.append(event(attempt=key, request="r" + key, decision="d" + key))
            records.append(feedback(attempt=key, ident="f" + key, **case))
        dataset = build_dataset(events, records)
        report = analyze_dataset(dataset)
        self.assertEqual(report["attempt_score_status_counts"], {"scored": 2, "unscored": 2, "missing": 1})
        self.assertEqual(report["attempt_outcome_counts"], {"pass": 0, "fail": 2, "unspecified": 3})
        self.assertEqual(report["attempt_termination_counts"]["censored"], 1)
        self.assertEqual(report["attempt_termination_counts"]["infra_error"], 1)
        self.assertEqual(report["linked_termination_counts"]["censored"], 1)
        self.assertEqual(report["linked_termination_counts"]["infra_error"], 1)
        self.assertEqual(report["linked_score_status_counts"]["missing"], 1)
        self.assertEqual(report["absent_feedback"], 0)
        self.assertEqual(report["scored_attempt_reward_known_sum"], 0.8)
        for row in dataset["attempts"]:
            original = next(item for item in records if item["attempt_id"] == row["attempt_id"])
            for field in ("score_status", "outcome", "reward", "termination"):
                self.assertEqual(row["feedback"][field], original[field])

    def test_request_only_feedback_is_unmatched_and_not_task_success(self):
        events = [event(scope_kind="request_only")]
        dataset = build_dataset(events, [feedback(), feedback(attempt="unseen", ident="f2")])
        self.assertEqual(dataset["attempts"], [])
        self.assertEqual(len(dataset["request_only_requests"]), 1)
        self.assertNotIn("feedback", dataset["request_only_requests"][0])
        self.assertEqual({row["reason"] for row in dataset["unmatched_feedback"]},
                         {"request_only_scope", "no_observed_attempt"})
        report = analyze_dataset(dataset)
        self.assertEqual((report["unique_attempts"], report["unique_requests"]), (0, 1))
        self.assertEqual(report["attempt_outcome_counts"]["pass"], 0)
        self.assertEqual(report["scored_attempt_reward_known_sum"], 0)
        self.assertEqual(report["unmatched_feedback"], 2)

    def test_dispatch_and_candidate_availability_are_distinct(self):
        events = [event("actual_action", data={"dispatched_members": ["D16", "D9", "D13"],
                                                "route": "proposal_review", "reused": False,
                                                "delivered": True, "collaboration_attempted": True}),
                  event("expert_completion", 2, data={"actor": "D16", "has_candidate": True}),
                  event("expert_completion", 3, data={"actor": "D9", "has_candidate": False}),
                  event("expert_completion", 4, data={"actor": "D13", "candidate_status": "unknown"})]
        stats = build_dataset(events)["attempts"][0]["statistics"]
        self.assertEqual(stats["expert_dispatch_count"], 3)
        self.assertEqual(stats["candidate_availability"], {"available": 1, "unavailable": 1, "unknown": 1})
        self.assertEqual(stats["candidate_availability_by_actor"]["D9"]["unavailable"], 1)
        self.assertEqual(stats["actual_route_counts"], {"proposal_review": 1})
        self.assertEqual(stats["actual_action_flags"]["delivered"]["yes"], 1)
        self.assertEqual(stats["actual_action_flags"]["reused"]["no"], 1)

    def test_token_subtotals_do_not_impute_missing_usage(self):
        events = [event("resource_cost", data={
            "reported_prompt_tokens": 12, "reported_completion_tokens": None,
            "reported_total_tokens": None, "calls_missing_usage": 2,
            "request_wall_seconds": 1.5,
            "model_calls": [{"status": "completed"}, {"status": "cancelled"}],
        }), event("resource_cost", request="r2", decision="d2", data={
            "reported_prompt_tokens": None, "reported_completion_tokens": 7,
            "reported_total_tokens": 10, "calls_missing_usage": 1,
        }), event(request="r3", decision="d3")]
        totals = analyze_dataset(build_dataset(events))["all_observation_statistics"]["resources"]
        self.assertEqual((totals["prompt_known_subtotal"], totals["completion_known_subtotal"],
                          totals["total_known_subtotal"]), (12, 7, 10))
        self.assertEqual((totals["prompt_reports_missing"], totals["completion_reports_missing"],
                          totals["total_reports_missing"]), (1, 1, 1))
        self.assertEqual(totals["calls_missing_usage_reported"], 3)
        self.assertEqual(totals["requests_without_resource_report"], 1)
        self.assertEqual(totals["request_wall_seconds_known_subtotal"], 1.5)
        self.assertEqual(totals["request_wall_reports_missing"], 1)
        self.assertEqual(totals["model_call_status_counts"], {"completed": 1, "cancelled": 1})

    def test_unknown_payload_and_nested_features_never_escape_default_export(self):
        secret = "SENSITIVE_PROMPT_PATH_MODEL_URL_AND_RESPONSE"
        events = [event(data={"prompt": secret, "response": secret,
                              "features": {secret: 123, "turn_count": 3, "nested": {"x": secret}},
                              "metadata": {"source_path": secret}, "unknown_extra": secret}),
                  event("shadow_action", 2, data={"action": {"name": secret, "private": secret}}),
                  event("expert_completion", 3, data={"actor": secret, "has_candidate": secret}),
                  event("resource_cost", 4, data={"model_calls": [{"status": secret, "model": secret}]})]
        dataset = build_dataset(events)
        report = analyze_dataset(dataset)
        encoded = json.dumps({"dataset": dataset, "report": report})
        self.assertNotIn(secret, encoded)
        self.assertNotIn("features", encoded)
        self.assertNotIn("decision_references", dataset["attempts"][0])
        self.assertIn("no causal effects", report["interpretation"])
        self.assertIn("policy training", report["interpretation"])

    def test_optional_decision_states_export_only_allowlisted_structural_features(self):
        secret = "PRIVATE_CONTENT_OR_MODEL_OR_SOURCE_PATH"
        features = {
            "message_count": 4, "user_message_count": 1, "tool_calls_observed": 2,
            "tool_results_observed": 2, "matched_tool_results": 2, "context_content_chars": 700,
            "prior_completed_requests": 1, "prior_collaboration_events": 0,
            "prior_reported_completion_tokens": None, "prior_calls_missing_usage": 1,
            "prior_model_errors": 0, "prior_length_responses": 0,
            "effective_message_count": 4, "auxiliary_budget_seconds": 120.0,
            "remaining_event_seconds": 119.5, "collaboration_allowed": True,
            "stall_observed": False, "compact_reused": False,
            "execution_phase": "tool_continuation", "requested_mode": "auto",
            "history_scope": "process_local_completed_requests",
        }
        raw_features = {**features, "model_configuration": {"model": secret},
                        "prompt": secret, secret: 42, "unapproved_numeric_feature": 99}
        events = [event(data={"features": raw_features}),
                  event("shadow_action", 2, data={"action": {"name": "D16_ONLY", "private": secret}}),
                  event("actual_action", 3, data={"route": "proposal_review"})]
        dataset = build_dataset(events, [feedback()], include_decisions=True)
        reference = dataset["attempts"][0]["decision_references"][0]
        self.assertEqual(reference["predecision_features"], features)
        self.assertEqual(reference["decision_state_event_id"], events[0]["event_id"])
        self.assertEqual(reference["shadow_action_names"], ["D16_ONLY"])
        self.assertEqual(reference["actual_routes"], ["proposal_review"])
        self.assertNotIn(secret, json.dumps(dataset))
        self.assertNotIn("unapproved_numeric_feature", json.dumps(dataset))
        self.assertNotIn("reward", reference)
        self.assertEqual(json.dumps(dataset).count('"reward"'), 1)

    def test_optional_features_redact_invalid_types_and_unknown_categories(self):
        secret = "PRIVATE_ARBITRARY_STRING"
        events = [event(data={"features": {
            "message_count": secret, "user_message_count": True,
            "prior_reported_completion_tokens": None, "stall_observed": secret,
            "execution_phase": secret, "requested_mode": {"secret": secret},
            "history_scope": secret,
        }}), event("shadow_action", 2, data={"action": {"name": secret}}),
            event("actual_action", 3, data={"route": secret})]
        dataset = build_dataset(events, include_decisions=True)
        reference = dataset["attempts"][0]["decision_references"][0]
        features = reference["predecision_features"]
        for key in ("message_count", "user_message_count", "prior_reported_completion_tokens", "stall_observed"):
            self.assertIsNone(features[key])
        for key in ("execution_phase", "requested_mode", "history_scope"):
            self.assertEqual(features[key], "unknown")
        self.assertEqual(reference["shadow_action_names"], ["unknown"])
        self.assertEqual(reference["actual_routes"], ["unknown"])
        self.assertNotIn(secret, json.dumps(dataset))

    def test_feature_free_full_old_fixture_and_executor_delivery_remain_distinct(self):
        events = [event(), event("shadow_action", 2, data={"action": "D16_ONLY"}),
                  event("actual_action", 3, data={"route": "proposal_review", "delivered": None,
                                                  "dispatched_members": ["D16"]}),
                  event("expert_completion", 4, data={"actor": "D16", "has_candidate": True}),
                  event("executor_action", 5, data={"advice_in_request": True}),
                  event("resource_cost", 6, data={"reported_completion_tokens": 8}),
                  event("request_end", 7, data={"status": "returned"})]
        dataset = build_dataset(events, [feedback()], include_decisions=True)
        row = dataset["attempts"][0]
        self.assertEqual(row["decision_references"][0]["predecision_features"], {})
        self.assertEqual(row["statistics"]["actual_action_flags"]["delivered"],
                         {"yes": 0, "no": 0, "unknown": 1})
        self.assertEqual(row["statistics"]["executor_advice_in_request_counts"],
                         {"yes": 1, "no": 0, "unknown": 0})
        self.assertEqual(build_dataset(list(reversed(events)), [feedback()], include_decisions=True), dataset)

    def test_multiple_resource_snapshots_are_rejected_after_identical_event_dedupe(self):
        first = event("resource_cost", data={"reported_prompt_tokens": 10})
        second = event("resource_cost", 2, data={"reported_prompt_tokens": 20, "private": "SECRET"})
        dataset = build_dataset([first, first])
        self.assertEqual(dataset["attempts"][0]["statistics"]["resources"]["prompt_known_subtotal"], 10)
        with self.assertRaisesRegex(OfflineValidationError,
                                    "line 2: multiple resource_cost.*line 1") as cm:
            build_dataset([first, second])
        self.assertNotIn("SECRET", str(cm.exception))

    def test_invalid_contracts_nonfinite_numbers_and_unknown_envelope_fields_are_safe(self):
        for invalid in ({**event(), "sequence": 0}, {**event(), "sequence": True}, {**event(), "event_id": "PRIVATE_TEXT"},
                        {**event(), "unknown": "PRIVATE_TEXT"},
                        event(data={"PRIVATE_TEXT": float("nan")})):
            with self.assertRaises(OfflineValidationError) as cm:
                build_dataset([invalid])
            self.assertNotIn("PRIVATE_TEXT", str(cm.exception))
        for invalid in (feedback(status="unscored", reward=0), feedback(reward=None),
                        feedback(reward=True), feedback(reward="1.0"),
                        feedback(reward=float("inf")), {**feedback(), "source_ref": "PRIVATE_TEXT"}):
            with self.assertRaises(OfflineValidationError) as cm:
                build_dataset([event()], [invalid])
            self.assertNotIn("PRIVATE_TEXT", str(cm.exception))
        for field in ("source_kind", "source_ref", "schema_version"):
            invalid = feedback()
            invalid.pop(field)
            with self.assertRaises(OfflineValidationError):
                build_dataset([event()], [invalid])
        for field in ("schema_version", "evidence_kind"):
            invalid = event()
            invalid.pop(field)
            with self.assertRaises(OfflineValidationError):
                build_dataset([invalid])

    def test_jsonl_loader_rejects_duplicate_keys_and_bad_json_with_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.jsonl"
            for text in ('{"secret":"PRIVATE_TEXT","secret":2}',
                         '{"secret":NaN}', 'PRIVATE_TEXT'):
                path.write_text("\n" + text + "\n", encoding="utf-8")
                with self.assertRaisesRegex(OfflineValidationError, "events line 2: invalid JSON") as cm:
                    load_events(path)
                self.assertNotIn("PRIVATE_TEXT", str(cm.exception))

    def test_jsonl_import_and_cli_export_require_no_runtime_or_network(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            event_path, feedback_path = base / "events.jsonl", base / "feedback.jsonl"
            write_jsonl(event_path, [event(), event()])
            write_jsonl(feedback_path, [feedback(), feedback()])
            self.assertEqual(len(load_events(event_path)), 1)
            self.assertEqual(len(load_feedback(feedback_path)), 1)
            output = base / "export"
            report = export_dataset(event_path, feedback_path, output)
            self.assertEqual(json.loads((output / "report.json").read_text()), report)
            result = subprocess.run(
                [sys.executable, "-B", "-m", "collective_research.offline",
                 "--events", str(event_path), "--output", str(output), "--include-decisions"],
                cwd=ROOT, capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["absent_feedback"], 1)
            dataset = json.loads((output / "dataset.json").read_text())
            self.assertIn("decision_references", dataset["attempts"][0])
            self.assertEqual(dataset["attempts"][0]["feedback"]["score_status"], "missing")
            self.assertNotIn(temp, json.dumps(dataset))

    def test_empty_inputs_produce_honest_zero_observations(self):
        dataset = build_dataset([])
        report = analyze_dataset(dataset)
        self.assertEqual(report["unique_attempts"], 0)
        self.assertEqual(report["linked_feedback"], 0)
        self.assertEqual(report["attempt_score_status_counts"], {"scored": 0, "unscored": 0, "missing": 0})


if __name__ == "__main__":
    unittest.main()
