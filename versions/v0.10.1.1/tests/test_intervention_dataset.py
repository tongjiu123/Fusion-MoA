"""B0 offline export: identity, missingness, masks, grouping, and privacy."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from uuid import UUID, uuid4

from collective_research.contracts import ACTIONS
from controlled_intervention.contracts import Assignment, BlockPlan, BranchRecord, ExperimentProtocol, SharedMemo
from controlled_intervention.dataset import DatasetValidationError, assemble_dataset, export_block, grouped_split


def plan_fixture(domain="real_harness"):
    protocol = ExperimentProtocol(
        schema_version="fusion.intervention.protocol.v1", protocol_id=uuid4(), run_id=uuid4(), group_id=uuid4(),
        decision={"registration_id": uuid4(), "external_request_index": 2, "selected_before_outcome": True,
                  "pending_tool_operations": 0, "native_harness_checkpoint": True},
        randomization="complete_block_random_permutation", seed=17, remaining_agent_seconds=20,
        verifier_seconds=5, memo_condition="shared_precomputed", followup_policy="inherited_auto",
        domain=domain, authorized_isolated_research=True,
    )
    memo = SharedMemo(schema_version="fusion.intervention.memo.v1", memo_id=uuid4(),
                      condition="shared_precomputed", content="SECRET_MEMO_CONTENT /private/capture",
                      finish_reason="stop", elapsed_seconds=3, auxiliary_budget_seconds=10,
                      review_budget_seconds=7, usage={"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 15, "private_extra": 12345}, source="measured_d12_generation")
    block_id, snapshot_id, config_id = uuid4(), uuid4(), uuid4()
    assignments = [Assignment(
        schema_version="fusion.intervention.assignment.v1", assignment_id=uuid4(),
        snapshot_id=snapshot_id, configuration_id=config_id, protocol_id=protocol.protocol_id,
        block_id=block_id, run_id=protocol.run_id, group_id=protocol.group_id,
        trial_id=uuid4(), attempt_id=uuid4(), action=action, members=list(ACTIONS[action]),
        order_index=index, block_size=4, seed=17, randomization=protocol.randomization,
        randomization_unit="execution_slot_within_block", marginal_assignment_probability=0.25,
        conditional_assignment_probability=1 / (4 - index), arm_inclusion_probability=1.0,
        memo_id=memo.memo_id, memo_condition="shared_precomputed", followup_policy="inherited_auto",
    ) for index, action in enumerate(protocol.arms)]
    return BlockPlan(schema_version="fusion.intervention.block.v1", block_id=block_id,
                     snapshot_id=snapshot_id, configuration_id=config_id, protocol=protocol,
                     memo=memo, assignments=assignments)


def record_fixture(plan, index=0, **updates):
    assignment = plan.assignments[index]
    data = dict(
        schema_version="fusion.intervention.branch.v1", assignment=assignment,
        domain=plan.protocol.domain, evidence_type="executed_intervention", environment_restored=True,
        harness_resumed=True, intervention_consumed=True,
        dispatch=[{"private": "SECRET_DISPATCH"}], expert_completions=[{"content": "SECRET_MODEL_OUTPUT"}],
        outcome=dict(schema_version="fusion.intervention.outcome.v1", outcome_id=uuid4(),
                     attempt_id=assignment.attempt_id, source_ref=uuid4(), source_kind="external_verifier",
                     official=plan.protocol.domain == "real_harness", verifier_status="completed",
                     score_status="scored", reward=1.0, outcome="pass", agent_termination="completed",
                     elapsed_seconds=0.5),
        resources={"reported_completion_tokens": 8, "reported_prompt_tokens": 4,
                   "reported_total_tokens": 12, "calls_missing_usage": 0, "model_calls_count": 1,
                   "agent_wall_seconds": 2.0, "verifier_wall_seconds": 0.5, "gpu_seconds": None,
                   "private_config": "SECRET_ENDPOINT"}, protocol_errors=[],
    )
    data.update(updates)
    return BranchRecord(**data)


class InterventionDatasetTests(unittest.TestCase):
    def test_exposure_is_distinct_from_assignment_and_contains_no_opinion_text(self):
        plan = plan_fixture()
        record = record_fixture(plan, 1, dispatch=[{"actor":"D16","status_code":200,"private":"SECRET"}],
            expert_completions=[{"actor":"D16","status":"ok","content":"SECRET"}])
        row = assemble_dataset(plan,[record])["rows"][1]
        self.assertEqual(row["actual_dispatch"], [{"actor":"D16","status_code":200}])
        self.assertTrue(row["expert_completion"][0]["completed_nonempty"])
        self.assertNotIn("SECRET",json.dumps(row))
        record.dispatch = [{"actor":"D13"}]
        with self.assertRaisesRegex(DatasetValidationError,"unassigned expert"):
            assemble_dataset(plan,[record])

    def test_every_preregistered_arm_retained_with_grouped_identity_and_probabilities(self):
        plan = plan_fixture()
        dataset = assemble_dataset(plan, [record_fixture(plan)])
        self.assertEqual(len(dataset["rows"]), 4)
        self.assertEqual(len({row["attempt_id"] for row in dataset["rows"]}), 4)
        self.assertEqual({row["group_split_key"] for row in dataset["rows"]}, {str(plan.protocol.group_id)})
        self.assertEqual({row["block_id"] for row in dataset["rows"]}, {str(plan.block_id)})
        self.assertEqual(dataset["independent_unit"], "group_id")
        self.assertFalse(dataset["summary"]["complete_block_coverage"])
        for row in dataset["rows"]:
            self.assertEqual(row["marginal_assignment_probability"], 0.25)
            self.assertEqual(row["conditional_assignment_probability"], 1 / (4 - row["order_index"]))
            self.assertEqual(row["model_configuration_ref"]["configuration_id"], str(plan.configuration_id))

    def test_missing_reward_is_null_not_failure_or_zero(self):
        dataset = assemble_dataset(plan_fixture(), [])
        for row in dataset["rows"]:
            self.assertEqual(row["result_status"], "missing")
            self.assertEqual(row["outcome"]["agent_termination"], "not_run")
            self.assertEqual(row["outcome"]["verifier_status"], "missing")
            self.assertIsNone(row["outcome"]["reward"])
            self.assertIsNone(row["outcome"]["outcome"])
            self.assertFalse(row["mask"]["success_label"])
            self.assertTrue(all(value is None for value in row["resources"].values()))
        self.assertEqual(dataset["summary"]["observed_failures"], 0)

    def test_official_pass_survives_agent_censoring_and_failure_remains_a_label(self):
        plan = plan_fixture()
        censored = record_fixture(plan)
        censored.outcome.agent_termination = "censored"
        failed = record_fixture(plan, 1)
        failed.outcome.reward, failed.outcome.outcome = 0.0, "fail"
        dataset = assemble_dataset(plan, [censored, failed])
        self.assertTrue(dataset["rows"][0]["mask"]["official_score"])
        self.assertTrue(dataset["rows"][0]["eligible_for_real_model_training"])
        self.assertTrue(dataset["rows"][1]["mask"]["success_label"])
        self.assertEqual(dataset["rows"][1]["outcome"]["reward"], 0.0)
        self.assertEqual(dataset["summary"]["censored_arms"], 1)
        self.assertEqual(dataset["summary"]["observed_failures"], 1)

    def test_unknown_and_partial_cost_not_filled_or_tied_to_success(self):
        plan = plan_fixture()
        record = record_fixture(plan, resources={"agent_wall_seconds": 2.5,
                                                "reported_total_tokens": 8, "calls_missing_usage": 1})
        record.outcome.verifier_status, record.outcome.score_status = "timeout", "unscored"
        record.outcome.reward, record.outcome.outcome = None, None
        row = assemble_dataset(plan, [record])["rows"][0]
        self.assertIsNone(row["resources"]["reported_completion_tokens"])
        self.assertIsNone(row["resources"]["gpu_seconds"])
        self.assertEqual(row["resources"]["reported_total_tokens"], 8)
        self.assertFalse(row["mask"]["cost"]["reported_total_tokens"])
        self.assertTrue(row["mask"]["cost"]["agent_wall_seconds"])
        self.assertTrue(row["eligible_for_real_model_cost_training"]["agent_wall_seconds"])
        self.assertFalse(row["mask"]["success_label"])

    def test_synthetic_scores_preserved_but_never_real_training_or_causal(self):
        plan = plan_fixture("synthetic")
        dataset = assemble_dataset(plan, [record_fixture(plan, i) for i in range(4)])
        self.assertTrue(dataset["summary"]["complete_block_coverage"])
        for row in dataset["rows"]:
            self.assertTrue(row["mask"]["executed_intervention"])
            self.assertTrue(row["mask"]["observed_score"])
            self.assertEqual(row["outcome"]["reward"], 1.0)
            self.assertFalse(row["mask"]["official_score"])
            self.assertFalse(row["eligible_for_real_model_training"])
            self.assertFalse(row["eligible_for_causal_analysis"])
            self.assertFalse(any(row["eligible_for_real_model_cost_training"].values()))

    def test_injection_invalid_or_unconsumed_records_are_not_causal_even_if_scored(self):
        plan = plan_fixture()
        variants = [dict(evidence_type="information_injection"), dict(evidence_type="invalid_execution"),
                    dict(evidence_type="not_executed"), dict(environment_restored=False),
                    dict(harness_resumed=False), dict(intervention_consumed=False),
                    dict(protocol_errors=["SECRET_FAILURE_PATH"])]
        for changes in variants:
            with self.subTest(changes=changes):
                row = assemble_dataset(plan, [record_fixture(plan, **changes)])["rows"][0]
                self.assertTrue(row["mask"]["official_score"])
                self.assertFalse(row["mask"]["executed_intervention"])
                self.assertFalse(row["eligible_for_causal_analysis"])
                self.assertFalse(row["eligible_for_real_model_training"])
                self.assertFalse(any(row["mask"]["cost"].values()))

    def test_duplicate_extra_conflicting_and_mismatched_outcomes_rejected(self):
        plan = plan_fixture()
        record = record_fixture(plan)
        for records in ([record, record], [record_fixture(plan_fixture())]):
            with self.assertRaises(DatasetValidationError):
                assemble_dataset(plan, records)
        record.outcome.attempt_id = uuid4()
        with self.assertRaisesRegex(DatasetValidationError, "outcome attempt"):
            assemble_dataset(plan, [record])
        a, b = record_fixture(plan), record_fixture(plan, 1)
        b.outcome.outcome_id = a.outcome.outcome_id
        with self.assertRaisesRegex(DatasetValidationError, "outcome identifier"):
            assemble_dataset(plan, [a, b])

    def test_frozen_assignment_binding_checks_every_identifier_and_design_field(self):
        plan = plan_fixture()
        changes = {name: uuid4() for name in (
            "assignment_id", "snapshot_id", "configuration_id", "protocol_id", "block_id",
            "run_id", "group_id", "trial_id", "memo_id")}
        changes.update(seed=18, marginal_assignment_probability=0.5,
                       conditional_assignment_probability=0.5, action="D16_ONLY", members=["D9"])
        for field, value in changes.items():
            with self.subTest(field=field):
                record = record_fixture(plan)
                record.assignment = record.assignment.model_copy(update={field: value})
                with self.assertRaises(DatasetValidationError):
                    assemble_dataset(plan, [record])
        bad_plan = plan.model_copy(update={"configuration_id": uuid4()})
        with self.assertRaises(DatasetValidationError):
            assemble_dataset(bad_plan, [])
        with self.assertRaises(DatasetValidationError):
            assemble_dataset(plan, [record_fixture(plan, domain="synthetic")])

    def test_memo_is_accounted_once_without_private_content_or_payloads(self):
        plan = plan_fixture()
        records = [record_fixture(plan, i) for i in range(4)]
        records[0].protocol_errors = ["SECRET_ERROR_CONTENT /private/capture"]
        dataset = assemble_dataset(plan, records)
        serialized = json.dumps(dataset)
        self.assertNotIn("SECRET_", serialized)
        self.assertNotIn("/private/capture", serialized)
        self.assertNotIn("private_extra", serialized)
        shared = dataset["shared_memo_resources"]
        self.assertEqual(shared["count"], 1)
        self.assertEqual(shared["elapsed_seconds"], 3)
        self.assertEqual(shared["usage"]["total_tokens"], 15)
        self.assertEqual(sum(row["resources"]["reported_total_tokens"] for row in dataset["rows"]), 48)
        self.assertTrue(all("memo_cost" not in row for row in dataset["rows"]))

    def test_export_and_cli_validate_directory_binding_and_refuse_overwrite(self):
        plan = plan_fixture()
        record = record_fixture(plan)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "block.json").write_text(plan.model_dump_json())
            branch = root / "branches" / str(record.assignment.attempt_id)
            branch.mkdir(parents=True)
            (branch / "result.json").write_text(record.model_dump_json())
            output = root / "dataset.json"
            dataset = export_block(root, output)
            self.assertEqual(json.loads(output.read_text()), dataset)
            with self.assertRaises(FileExistsError):
                export_block(root, output)
            process = subprocess.run([sys.executable, "-m", "controlled_intervention.dataset",
                                      "--block", str(root), "--output", str(root / "cli.json")],
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout)["missing_arms"], 3)
            branch.rename(branch.with_name(str(uuid4())))
            with self.assertRaisesRegex(DatasetValidationError, "directory"):
                export_block(root, root / "bad.json")

    def test_duplicate_json_keys_and_nonfinite_resource_values_rejected(self):
        plan = plan_fixture()
        for value in (float("nan"), -1, True, "123"):
            with self.subTest(value=value), self.assertRaises(DatasetValidationError):
                assemble_dataset(plan, [record_fixture(plan, resources={"agent_wall_seconds": value})])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = plan.model_dump_json()
            (root / "block.json").write_text('{"block_id":"bad",' + data[1:])
            with self.assertRaises(DatasetValidationError):
                export_block(root, root / "out.json")

    def test_group_split_keeps_related_blocks_together_and_is_seeded_order_stable(self):
        rows = []
        for group_index in range(20):
            plan = plan_fixture()
            first = assemble_dataset(plan, [])["rows"]
            for row in first:
                row["group_id"] = row["group_split_key"] = str(UUID(int=group_index + 1))
            second = [dict(row, block_id=str(uuid4()), snapshot_id=str(uuid4())) for row in first]
            rows.extend(first + second)
        fractions = {"train": 0.6, "validation": 0.2, "test": 0.2}
        split = grouped_split(rows, seed=47, fractions=fractions)
        membership = lambda result: {row["group_id"]: name for name, values in result.items() for row in values}
        self.assertEqual(membership(split), membership(grouped_split(list(reversed(rows)), seed=47, fractions=fractions)))
        self.assertEqual(sum(map(len, split.values())), len(rows))
        seen = set()
        for values in split.values():
            groups = {row["group_id"] for row in values}
            self.assertFalse(groups & seen)
            seen.update(groups)
        self.assertNotEqual(membership(split), membership(grouped_split(rows, seed=99, fractions=fractions)))
        with self.assertRaises(DatasetValidationError):
            grouped_split(rows, seed=47, fractions={"train": 1})
        with self.assertRaises(DatasetValidationError):
            grouped_split([dict(rows[0], group_split_key="wrong")], seed=47, fractions=fractions)


if __name__ == "__main__":
    unittest.main()
