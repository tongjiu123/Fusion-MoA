"""CPU-only whole-trial assignment checks through inherited orchestration."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

import httpx

from collective_research.contracts import ACTIONS
from controlled_intervention.session import export_configuration
from core_parity_probe import ACTORS, MEMO, OPINIONS, SAMPLING, TOOLS, envelope, tool_message, text_content
from randomized_trial.controller import TrialController
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint


class RandomizedControllerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fusion-randomized-controller-")
        self.root = Path(self.temp.name)
        self.calls, self.controllers = [], []
        self.handler = None
        self.executor_count = 0

        async def transport(request):
            body = json.loads(request.content)
            system = text_content(body["messages"][0])
            phase = "memo" if "[MOA internal Current Action Memo" in system else "review" if body["model"] in ACTORS else "executor"
            self.calls.append({"phase": phase, "body": body})
            if self.handler is not None:
                response = await self.handler(body, phase)
                if response is not None:
                    return response
            if phase == "executor":
                self.executor_count += 1
                return httpx.Response(200, json=envelope("D12", finish="tool_calls",
                    message=tool_message(f"call-{self.executor_count}", f"setting-{self.executor_count}")))
            return httpx.Response(200, json=envelope(body["model"], MEMO if phase == "memo" else OPINIONS[body["model"]]))

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        profiles = {actor: {"enabled": True, "max_tokens": 768, "timeout_seconds": 120,
                            "chat_template_kwargs": {"enable_thinking": False}} for actor in ACTORS}
        self.source = GenericMOAOrchestrator(executor=ModelEndpoint("D12", "https://offline.invalid/D12/v1"),
            analysts={actor: ModelEndpoint(actor, f"https://offline.invalid/{actor}/v1") for actor in ACTORS},
            run_id="randomized-fixture", trace_path=self.root/"source.jsonl", client=self.client,
            analyst_deadline_seconds=120, analyst_max_tokens=768, executor_timeout_seconds=10,
            executor_max_tokens=2048, output_recovery_max_tokens=512,
            default_collaboration_mode="initial_panel", panel_strategy="proposal_review",
            solver_profiles=deepcopy(profiles), proposal_review_profiles={
                "proposal": {"max_tokens": 768, "chat_template_kwargs": {"enable_thinking": False}},
                "reviewers": profiles}, coordination_mode="off")
        self.configuration = export_configuration(self.source)

    async def asyncTearDown(self):
        for controller in self.controllers:
            await controller.aclose()
        await self.source.aclose()
        await self.client.aclose()
        self.temp.cleanup()

    def controller(self, action="D16_ONLY", **kwargs):
        assignment = {key: str(uuid4()) for key in ("run_id", "trial_id", "attempt_id", "task_id")}
        assignment.update(action=action, members=list(ACTIONS[action]))
        output = self.root / assignment["attempt_id"]
        options = {} if "deadline_provider" in kwargs or "deadline" in kwargs else {"deadline": time.monotonic()+900}
        options.update(kwargs)
        controller = TrialController(self.configuration, assignment, output/"trace.jsonl",
            output/"observation.jsonl", output, client=self.client, **options)
        self.controllers.append(controller)
        body = {"model": "fusion-fixture", "metadata": {"task_id": assignment["task_id"]},
                "messages": [{"role": "system", "content": "Preserve current work."},
                             {"role": "user", "content": "Inspect the current setting."}],
                "tools": deepcopy(TOOLS), "stream": False, "max_tokens": 2048, **deepcopy(SAMPLING)}
        return controller, body

    @staticmethod
    def next_request(body, result):
        body = deepcopy(body)
        message = deepcopy(result.payload["choices"][0]["message"])
        body["messages"].append(message)
        for call in message.get("tool_calls") or []:
            body["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": "observed-setting"})
        return body

    async def target(self, controller, body):
        prefix = await controller.complete(body)
        target = self.next_request(body, prefix)
        result = await controller.complete(target)
        return target, result

    async def test_four_sets_are_exact_only_at_target_and_full_prefix_unchanged(self):
        for action in ("NO_COLLABORATION", "D16_ONLY", "D9_ONLY", "D16_D9"):
            with self.subTest(action=action):
                controller, body = self.controller(action)
                start = len(self.calls)
                prefix = await controller.complete(body)
                prefix_calls = self.calls[start:]
                self.assertEqual([call["body"]["model"] for call in prefix_calls if call["phase"] == "review"], list(ACTORS))
                self.assertEqual(controller.receipt()["target_status"], "not_reached_yet")
                request = self.next_request(body, prefix)
                target = await controller.complete(request)
                receipt = controller.receipt()
                self.assertTrue(receipt["consult_consumed"])
                self.assertEqual([call["actor"] for call in receipt["dispatch"]], list(ACTIONS[action]))
                self.assertEqual(receipt["target_detail"]["proposal"]["finish_reason"], "stop")
                self.assertLessEqual(receipt["target_detail"]["remaining_auxiliary_seconds_after_memo"], 120)
                self.assertEqual(receipt["target_detail"]["delivered_packet"]["consult_memo"], MEMO)
                before = len([c for c in self.calls if c["phase"] == "memo"])
                await controller.complete(self.next_request(request, target))
                self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), before)
                self.assertEqual(controller._orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])
                executor = [c for c in self.calls[start:] if c["phase"] == "executor"][1]["body"]
                self.assertEqual(executor["tools"], TOOLS)
                self.assertTrue(any(m.get("role") == "tool" and m.get("content") == "observed-setting" for m in executor["messages"]))

    async def test_independent_memo_per_trial_not_shared(self):
        for _ in range(2):
            controller, body = self.controller("NO_COLLABORATION")
            await self.target(controller, body)
        # One inherited prefix Memo AND one target Memo for each independent trial.
        self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), 4)
        for controller in self.controllers:
            self.assertEqual(len([c for c in controller.receipt()["target_calls"] if c["purpose"] == "memo"]), 1)

    async def test_same_orchestrator_identity_and_state_through_target(self):
        controller, body = self.controller()
        original = controller._orchestrator
        prefix = await controller.complete(body)
        task_id = controller._task_id
        self.assertIn(task_id, original._initial_panel_tasks)
        await controller.complete(self.next_request(body, prefix))
        self.assertIs(controller._orchestrator, original)
        self.assertIn(task_id, original._initial_panel_tasks)
        self.assertEqual(original.request_count, 2)
        self.assertEqual(original.coordination_observer.mode, "shadow")
        self.assertEqual(self.source.coordination_observer.mode, "off")

    async def test_toolless_requests_do_not_advance_target(self):
        controller, body = self.controller()
        without = deepcopy(body)
        without.pop("tools")
        await controller.complete(without)
        self.assertEqual(controller.receipt()["external_task_requests"], 0)
        await self.target(controller, body)
        self.assertTrue(controller.receipt()["consult_consumed"])
        self.assertEqual(controller.receipt()["arrivals"], 3)

    async def test_ineligible_second_request_does_not_select_a_later_one(self):
        controller, body = self.controller()
        await controller.complete(body)
        second = deepcopy(body)
        second["messages"].append({"role": "user", "content": "Another instruction, without tool results."})
        result = await controller.complete(second)
        await controller.complete(self.next_request(second, result))
        self.assertFalse(controller.receipt()["consult_consumed"])
        self.assertIn("ineligible", controller.receipt()["target_status"])

    async def test_final_before_target_is_not_reached_and_no_reward_is_inferred(self):
        controller, body = self.controller()
        await controller.complete(body)
        await controller.aclose()
        self.assertEqual(controller.receipt()["target_status"], "not_reached")
        self.assertNotIn("reward", controller.receipt())

    async def test_retry_of_target_cannot_assign_twice(self):
        controller, body = self.controller()
        target, _ = await self.target(controller, body)
        memo_count = len([c for c in self.calls if c["phase"] == "memo"])
        await controller.complete(target)
        self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), memo_count)
        self.assertEqual(controller.receipt()["external_task_requests"], 2)
        self.assertTrue(controller.receipt()["requests"][-1]["retry_of_previous_task_request"])
        self.assertEqual(controller.receipt()["requests"][-1]["execution_mode"], "auto")

    async def test_cancellation_consumes_target_and_restores_profiles(self):
        controller, body = self.controller()
        prefix = await controller.complete(body)
        target = self.next_request(body, prefix)
        entered = asyncio.Event()
        async def wait_memo(body, phase):
            if phase == "memo":
                entered.set()
                await asyncio.Event().wait()
        self.handler = wait_memo
        task = asyncio.create_task(controller.complete(target))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.handler = None
        # The in-flight target is final, not left "assigned".
        self.assertEqual((controller.receipt()["target_status"], controller.receipt()["requests"][-1]["status"]),
                         ("cancelled", "cancelled"))
        await controller.complete(target)
        receipt = controller.receipt()
        self.assertTrue(receipt["consult_consumed"])
        self.assertEqual(receipt["target_detail"]["status"], "cancelled")
        self.assertEqual(receipt["external_task_requests"], 2)
        # The retry is inherited auto and never reopens the target.
        self.assertEqual(receipt["target_status"], "cancelled")
        await controller.aclose()
        self.assertEqual(controller.receipt()["target_status"], "cancelled")
        self.assertEqual(controller._orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])

    async def test_whole_deadline_includes_memo_and_never_restarts(self):
        controller, body = self.controller(deadline=time.monotonic()+.12)
        prefix = await controller.complete(body)
        target = self.next_request(body, prefix)
        async def slow_memo(body, phase):
            if phase == "memo":
                await asyncio.sleep(2)
        self.handler = slow_memo
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            await controller.complete(target)
        self.assertLess(time.monotonic()-started, .3)
        self.assertTrue(controller.receipt()["consult_consumed"])
        self.assertEqual((controller.receipt()["target_status"], controller.receipt()["target_detail"]["status"]),
                         ("cancelled", "cancelled"))
        with self.assertRaises(TimeoutError):
            await controller.complete(target)
        with self.assertRaises(ValueError):
            controller.set_deadline(time.monotonic()+900)

    async def test_provider_is_pinned_once_not_refreshed_each_request(self):
        calls = []
        def provider():
            calls.append(1)
            return time.monotonic()+900
        controller, body = self.controller(deadline_provider=provider)
        await self.target(controller, body)
        self.assertEqual(calls, [1])

    async def test_explicit_disable_missing_task_id_and_identity_drift_rejected(self):
        controller, body = self.controller()
        for changed in ({**body, "moa": {"enabled": False}},
                        {**body, "metadata": {"task_id": controller._task_id, "moa": {"enabled": False}}, "moa": {"enabled": True}},
                        {**body, "metadata": {}}, {**body, "metadata": {"task_id": "different"}}):
            with self.assertRaises(ValueError):
                await controller.complete(changed)
        self.assertFalse(self.calls)
        self.assertFalse(controller.receipt()["consult_consumed"])

    async def test_top_level_moa_is_normalized_but_cannot_set_assignment(self):
        controller, body = self.controller("D9_ONLY")
        body["moa"] = {"mode": "always", "members": ["D16"]}
        await self.target(controller, body)
        self.assertEqual([c["actor"] for c in controller.receipt()["dispatch"]], ["D9"])

    async def test_target_memo_failure_is_recorded_not_relabelled_success(self):
        controller, body = self.controller()
        prefix = await controller.complete(body)
        async def incomplete(body, phase):
            if phase == "memo":
                return httpx.Response(200, json=envelope("D12", "unfinished", finish="length"))
        self.handler = incomplete
        await controller.complete(self.next_request(body, prefix))
        receipt = controller.receipt()
        self.assertEqual(receipt["target_detail"]["status"], "proposal_unavailable")
        self.assertEqual(receipt["dispatch"], [])
        self.assertTrue(receipt["consult_consumed"])

    async def test_bridge_optional_fields_and_argument_format_do_not_hide_completed_tool(self):
        controller, body = self.controller()
        prefix = await controller.complete(body)
        target = self.next_request(body, prefix)
        call = target["messages"][-2]["tool_calls"][0]
        call["index"] = 0
        call["function"]["arguments"] = json.dumps(json.loads(call["function"]["arguments"]), indent=2)
        await controller.complete(target)
        self.assertTrue(controller.receipt()["consult_consumed"])


if __name__ == "__main__":
    unittest.main()
