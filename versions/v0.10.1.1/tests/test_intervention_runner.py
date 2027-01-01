"""Actual local file/SQLite branches and external subprocess verifier; no GPU."""

import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import httpx

from controlled_intervention.contracts import BlockPlan, BranchRecord, ResumeProtocolError
from controlled_intervention.dataset import export_block
from controlled_intervention.runner import run_block
from controlled_intervention.synthetic import create_fixture, SyntheticHarness


class InterventionRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def fixture(self, root, fault="none", **kwargs):
        snapshot, models = await create_fixture(root, fault=fault, **kwargs)
        plan = await run_block(snapshot, root/"block", SyntheticHarness(fault), models.client)
        records = [BranchRecord.model_validate_json((root/"block"/"branches"/str(a.attempt_id)/"result.json").read_text())
                   for a in plan.assignments]
        return snapshot, models, plan, records

    async def test_real_local_tool_resume_four_arms_one_shared_memo_and_external_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"experiment"
            snapshot, models, plan, records = await self.fixture(root)
            self.assertEqual({r.assignment.action for r in records}, {"NO_COLLABORATION","D16_ONLY","D9_ONLY","D16_D9"})
            self.assertEqual(len(models.requests), 13)
            memos = [r for r in models.requests if r["model"] == "D12" and "[MOA internal Current Action Memo" in r["messages"][0]["content"]]
            self.assertEqual(len(memos), 1)
            for r in records:
                self.assertEqual(r.evidence_type, "executed_intervention")
                self.assertTrue(r.environment_restored and r.harness_resumed and r.intervention_consumed)
                self.assertEqual(r.outcome.reward, 1.0)
                self.assertEqual(r.outcome.source_kind, "external_verifier")
                self.assertFalse(r.outcome.official)
                self.assertEqual({d["actor"] for d in r.dispatch}, set(r.assignment.members))
                workspace = root/"block"/"branches"/str(r.assignment.attempt_id)/"workspace"
                self.assertEqual((workspace/"total.txt").read_text(), "11")
                with closing(sqlite3.connect(workspace/"state.sqlite")) as db:
                    self.assertEqual(db.execute("SELECT total FROM result").fetchall(), [(11,)])
                native = json.loads((workspace.parent/"harness_state"/"cursor.json").read_text())
                self.assertEqual(native["completed_tools"], 2)
                self.assertEqual(native["status"], "completed")
            self.assertFalse((root/"source-workspace"/"total.txt").exists())
            self.assertFalse((snapshot/"workspace"/"total.txt").exists())
            self.assertEqual(json.loads((snapshot/"harness_state"/"cursor.json").read_text())["completed_tools"], 1)
            dataset = export_block(root/"block", root/"dataset.json")
            self.assertEqual(len(dataset["rows"]), 4)
            self.assertTrue(all(not row["eligible_for_real_model_training"] for row in dataset["rows"]))

    async def test_seed_is_reproducible_and_probabilities_mean_slot_assignment(self):
        with tempfile.TemporaryDirectory() as temp:
            first = await self.fixture(Path(temp)/"one", seed=37)
            second = await self.fixture(Path(temp)/"two", seed=37)
            self.assertEqual([a.action for a in first[2].assignments], [a.action for a in second[2].assignments])
            self.assertNotEqual(first[2].block_id, second[2].block_id)
            for a in first[2].assignments:
                self.assertEqual(a.marginal_assignment_probability, 0.25)
                self.assertEqual(a.conditional_assignment_probability, 1/(4-a.order_index))
                self.assertEqual(a.arm_inclusion_probability, 1)

    async def test_agent_censoring_preserves_completed_external_score_and_all_branches(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, records = await self.fixture(Path(temp)/"censored", "agent_timeout")
            self.assertEqual(len(records), 4)
            self.assertTrue(all(r.outcome.agent_termination == "censored" for r in records))
            self.assertTrue(all(r.outcome.reward == 1 and r.evidence_type == "executed_intervention" for r in records))

    async def test_verifier_timeout_never_becomes_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, records = await self.fixture(Path(temp)/"verifier", "verifier_timeout")
            self.assertTrue(all(r.outcome.verifier_status == "timeout" and r.outcome.reward is None for r in records))
            self.assertTrue(all(r.outcome.score_status == "unscored" for r in records))

    async def test_infrastructure_and_information_only_are_not_hidden_or_upgraded(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, _, errors = await self.fixture(Path(temp)/"infra", "harness_error")
            self.assertTrue(all(r.outcome.agent_termination == "infra_error" for r in errors))
            self.assertTrue(all(r.outcome.reward == 0 and r.outcome.verifier_status == "completed" for r in errors))
            _, _, _, replay = await self.fixture(Path(temp)/"replay", "replay_only")
            self.assertTrue(all(r.evidence_type == "information_injection" for r in replay))
            self.assertTrue(all(not r.harness_resumed for r in replay))

    async def test_failed_shared_memo_retains_cost_but_assigns_no_branch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"memo"
            snapshot, models = await create_fixture(root, fault="memo_failure")
            with self.assertRaises(ValueError):
                await run_block(snapshot, root/"block", SyntheticHarness("memo_failure"), models.client)
            self.assertEqual(len(models.requests), 1)
            failure = json.loads((root/"block"/"preflight-failure.json").read_text())
            self.assertIsNone(failure["reward"])
            self.assertEqual(failure["cost"]["usage"]["completion_tokens"], 12)
            registration = json.loads((root/"block"/"registration.json").read_text())
            self.assertEqual(failure["block_id"], registration["block_id"])
            self.assertEqual(len(registration["protocol"]["arms"]), 4)
            self.assertFalse((root/"block"/"block.json").exists())

    async def test_existing_results_are_never_overwritten_and_synthetic_cannot_use_live_transport(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"once"
            snapshot, models, _, _ = await self.fixture(root)
            with self.assertRaises(FileExistsError):
                await run_block(snapshot, root/"block", SyntheticHarness(), models.client)
            with self.assertRaises(PermissionError):
                await run_block(snapshot, root/"forbidden", SyntheticHarness(), lambda:httpx.AsyncClient(trust_env=False))

    async def test_real_domain_requires_separate_authorization_before_model_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"real"
            snapshot, models = await create_fixture(root)
            manifest_path = snapshot/"manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["protocol"]["domain"] = "real_harness"
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(PermissionError):
                await run_block(snapshot, root/"block", SyntheticHarness(), models.client)
            self.assertEqual(models.requests, [])
            class WrongDomain(SyntheticHarness):
                domain = "real_harness"
            with self.assertRaises(PermissionError):
                await run_block(snapshot,root/"mock-mislabeled-real",WrongDomain(),models.client,
                                live_model_authorization=True)
            self.assertEqual(models.requests, [])

    async def test_invalid_native_receipt_cannot_become_interventional_even_with_passing_artifact(self):
        class BadReceipt(SyntheticHarness):
            async def resume(self, branch, session, manifest):
                await super().resume(branch, session, manifest)
                raise ResumeProtocolError("native receipt disagrees with checkpoint")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"invalid"
            snapshot, models = await create_fixture(root)
            plan = await run_block(snapshot, root/"block", BadReceipt(), models.client)
            for a in plan.assignments:
                r = BranchRecord.model_validate_json((root/"block"/"branches"/str(a.attempt_id)/"result.json").read_text())
                self.assertEqual(r.outcome.reward, 1)
                self.assertEqual(r.evidence_type, "invalid_execution")
                self.assertTrue(r.protocol_errors)

    async def test_stale_agent_created_score_is_not_external_feedback(self):
        class StaleScore(SyntheticHarness):
            async def resume(self, branch, session, manifest):
                result = await super().resume(branch, session, manifest)
                (branch["workspace"].parent/"verifier-result.json").write_text('{"reward":1,"outcome":"pass"}')
                return result
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"stale"
            snapshot, models = await create_fixture(root)
            plan = await run_block(snapshot, root/"block", StaleScore(), models.client)
            for a in plan.assignments:
                r = BranchRecord.model_validate_json((root/"block"/"branches"/str(a.attempt_id)/"result.json").read_text())
                self.assertEqual(r.outcome.verifier_status, "error")
                self.assertIsNone(r.outcome.reward)

    async def test_cancelled_block_keeps_attempt_and_explicit_not_run_remaining_arms(self):
        class Paused(SyntheticHarness):
            async def resume(self, branch, session, manifest):
                await super().resume(branch, session, manifest)
                entered.set()
                await asyncio.Event().wait()
        entered = asyncio.Event()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"cancel"
            snapshot, models = await create_fixture(root)
            task = asyncio.create_task(run_block(snapshot,root/"block",Paused(),models.client))
            await asyncio.wait_for(entered.wait(),timeout=3)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            plan = BlockPlan.model_validate_json((root/"block"/"block.json").read_text())
            records = [BranchRecord.model_validate_json((root/"block"/"branches"/str(a.attempt_id)/"result.json").read_text()) for a in plan.assignments]
            self.assertEqual([r.outcome.agent_termination for r in records], ["cancelled","not_run","not_run","not_run"])
            self.assertTrue(all(r.outcome.reward is None for r in records))


if __name__ == "__main__":
    unittest.main()
