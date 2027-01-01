"""Offline private-session tests against real orchestration and MockTransport."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from uuid import UUID, uuid4, uuid5

import httpx

from collective_research.contracts import ACTIONS, Event
from controlled_intervention.contracts import Assignment, SharedMemo
from controlled_intervention.session import (
    IsolatedAuthorization, SharedMemoError, create_session, export_configuration, export_task_state,
    make_base, prepare_shared_memo, restore_task_state,
)
from core_parity_probe import ACTORS, MEMO, OPINIONS, SAMPLING, TOOLS, envelope, history, tool_message, text_content
from v0948_next.evidence_episode import EpisodeState
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint
from v0948_next.task_identity import GenericTaskIdentity, resolve_task_identity


class InterventionSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="fusion-private-session-")
        self.directory = Path(self.temporary.name)
        self.calls = []
        self.handler = None
        self.sessions = []

        async def transport(request):
            body = json.loads(request.content)
            system = text_content(body["messages"][0])
            phase = ("memo" if "[MOA internal Current Action Memo" in system else
                     "compact" if "read-only context compactor" in system else
                     "review" if body["model"] in ACTORS else "executor")
            self.calls.append({"body": deepcopy(body), "phase": phase,
                               "timeout": deepcopy(request.extensions.get("timeout"))})
            if self.handler is not None:
                response = await self.handler(body, phase)
                if response is not None:
                    return response
            if phase == "executor":
                return httpx.Response(200, json=envelope(
                    "D12", finish="tool_calls", message=tool_message("next", "next-setting")))
            content = MEMO if phase == "memo" else "Compact current evidence." if phase == "compact" else OPINIONS[body["model"]]
            return httpx.Response(200, json=envelope(body["model"], content))

        self.client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
        profiles = {actor: {"enabled": True, "max_tokens": 96 + i,
                            "timeout_seconds": 120, "temperature": .1 + i / 10,
                            "chat_template_kwargs": {"enable_thinking": False}}
                    for i, actor in enumerate(ACTORS)}
        self.source = GenericMOAOrchestrator(
            executor=ModelEndpoint("D12", "https://offline.invalid/D12/v1"),
            analysts={actor: ModelEndpoint(actor, f"https://offline.invalid/{actor}/v1") for actor in ACTORS},
            run_id="private-session-fixture", trace_path=self.directory / "source.jsonl", client=self.client,
            analyst_deadline_seconds=120, analyst_max_tokens=144, executor_timeout_seconds=9,
            executor_max_tokens=2048, output_recovery_max_tokens=128,
            default_collaboration_mode="initial_panel", panel_strategy="proposal_review",
            solver_profiles=deepcopy(profiles),
            proposal_review_profiles={"proposal": {"max_tokens": 192, "temperature": .37},
                                      "reviewers": profiles}, coordination_mode="shadow")
        self.request = {"model": "fusion-moa-fixture", "messages": history(),
                        "metadata": {"task_id": "registered-task", "moa": {"mode": "initial_panel"}},
                        "tools": deepcopy(TOOLS), "tool_choice": "auto", "parallel_tool_calls": False,
                        "max_tokens": 2000, "stream": False, "reasoning_effort": "high", **deepcopy(SAMPLING)}
        self.identity = resolve_task_identity(self.request["messages"], self.request["metadata"])
        self.configuration = export_configuration(self.source)
        self.state = export_task_state(self.source, self.identity)
        self.authorization = IsolatedAuthorization.create()

    async def asyncTearDown(self):
        for session in self.sessions:
            await session.aclose()
        await self.source.aclose()
        await self.client.aclose()
        self.temporary.cleanup()

    async def memo(self):
        return await prepare_shared_memo(
            self.configuration, self.state, self.request, self.client,
            self.directory / "memo.jsonl", source="synthetic_model_transport")

    def assignment(self, memo, action="D16_ONLY"):
        return Assignment(
            schema_version="fusion.intervention.assignment.v1", assignment_id=uuid4(),
            snapshot_id=uuid4(), configuration_id=uuid4(), protocol_id=uuid4(), block_id=uuid4(),
            run_id=uuid4(), group_id=uuid4(), trial_id=uuid4(), attempt_id=uuid4(),
            action=action, members=list(ACTIONS[action]), order_index=0, block_size=8, seed=17,
            randomization="complete_block_random_permutation", randomization_unit="execution_slot_within_block",
            marginal_assignment_probability=1 / 8, conditional_assignment_probability=1 / 8,
            arm_inclusion_probability=1.0, memo_id=memo.memo_id,
            memo_condition="shared_precomputed", followup_policy="inherited_auto")

    def session(self, memo, action="D16_ONLY", **overrides):
        assignment = self.assignment(memo, action)
        options = dict(authorization=self.authorization, assignment=assignment, memo=memo,
                       configuration=self.configuration, gateway_state=self.state, request=self.request,
                       client=self.client, trace_path=self.directory / f"{assignment.attempt_id}.jsonl",
                       observation_path=self.directory / f"{assignment.attempt_id}.collective.jsonl")
        options.update(overrides)
        session = create_session(**options)
        self.sessions.append(session)
        return session

    def phases(self, phase):
        return [call for call in self.calls if call["phase"] == phase]

    def executor_guidance(self):
        # The inherited normalizer folds system guidance into the first system
        # message. Inspect the actual HTTP body, not an assumed message position.
        text = text_content(self.phases("executor")[-1]["body"]["messages"][0])
        return text[text.index("[MOA D12 proposal and read-only reviews]"):]

    async def test_all_eight_actions_dispatch_exact_members_with_one_shared_memo(self):
        memo = await self.memo()
        before = deepcopy((self.configuration, self.state, self.request))
        for action, members in ACTIONS.items():
            with self.subTest(action=action):
                session = self.session(memo, action)
                result = await session.complete(self.request)
                self.assertEqual(result.status_code, 200)
                receipt = session.receipt()
                self.assertTrue(receipt["consumed"])
                self.assertEqual(receipt["request_index"], 1)
                self.assertEqual([c["actor"] for c in receipt["dispatch"]], list(members))
                self.assertEqual([c["actor"] for c in receipt["candidates"]], list(members))
                executor = self.phases("executor")[-1]["body"]
                guidance = self.executor_guidance()
                parsed = json.loads(guidance.rsplit("\n", 1)[1])
                self.assertEqual(parsed["consult_memo"], memo.content)
                self.assertEqual([review["actor"] for review in parsed["reviews"]], list(members))
                self.assertEqual(executor["tools"], self.request["tools"])
                for key, value in SAMPLING.items():
                    self.assertEqual(executor[key], value)
        self.assertEqual(len(self.phases("memo")), 1)
        self.assertEqual((self.configuration, self.state, self.request), before)
        self.assertEqual(self.source.d12_proposal_request_count, 0)

    async def test_shared_memo_accepts_nested_usage_details_without_fabricating_cost(self):
        async def handler(body, phase):
            if phase == "memo":
                payload = envelope("D12", MEMO)
                payload["usage"]["prompt_tokens_details"] = {"cached_tokens": 17}
                return httpx.Response(200, json=payload)
        self.handler = handler
        memo = await self.memo()
        self.assertEqual(memo.usage, {"prompt_tokens":120,"completion_tokens":12,"total_tokens":132})
        self.assertEqual(len(self.phases("memo")), 1)

    async def test_tool_stream_preserves_public_gateway_buffering_and_no_tool_mock_stream_fails_closed(self):
        self.request.update(stream=True, stream_options={"include_usage":True})
        memo = await self.memo()
        session = self.session(memo)
        async def sink(event):
            return None
        result = await session.complete(self.request, stream_sink=sink)
        self.assertEqual(result.status_code, 200)
        self.assertFalse(self.phases("executor")[-1]["body"]["stream"])
        self.assertNotIn("stream_options", self.phases("executor")[-1]["body"])
        self.request.pop("tools")
        no_tools = self.session(memo)
        before = len(self.calls)
        with self.assertRaisesRegex(ValueError, "offline no-tool streaming"):
            await no_tools.complete(self.request, stream_sink=sink)
        self.assertEqual(len(self.calls), before)
        self.assertFalse(no_tools.receipt()["consumed"])

    async def test_failed_and_truncated_reviews_keep_the_identical_memo(self):
        memo = await self.memo()

        async def handler(body, phase):
            if phase == "review":
                return (httpx.Response(503, json={"error": {"message": "offline failed review"}})
                        if body["model"] != "D9" else
                        httpx.Response(200, json=envelope("D9", "unfinished", finish="length")))
        self.handler = handler
        session = self.session(memo, "FULL_PANEL")
        await session.complete(self.request)
        guidance = self.executor_guidance()
        self.assertEqual(json.loads(guidance.rsplit("\n", 1)[1]), {"consult_memo": MEMO, "reviews": []})
        self.assertEqual({c["status"] for c in session.receipt()["candidates"]}, {"error", "truncated"})
        self.assertEqual(len(self.phases("memo")), 1)

    async def test_source_off_is_measured_privately_without_configuration_changes(self):
        self.source.coordination_observer.mode = "off"
        self.configuration = export_configuration(self.source)
        before = deepcopy(self.configuration)
        memo = await self.memo()
        observation_path = self.directory / "private-off-source.collective.jsonl"
        session = self.session(memo, observation_path=observation_path)
        await session.complete(self.request)
        self.assertEqual(self.source.coordination_observer.mode, "off")
        self.assertEqual(self.configuration, before)
        self.assertEqual(session.receipt()["observation_mode"], "shadow")
        self.assertTrue(session.receipt()["observation_privately_enabled"])
        measured_config = export_configuration(session._orchestrator)
        self.assertEqual({**measured_config, "coordination_mode": "off"}, before)
        events = [json.loads(line) for line in observation_path.read_text().splitlines()]
        costs = [event["data"] for event in events if event["event_type"] == "resource_cost"]
        self.assertEqual(len(costs), 1)
        self.assertEqual(costs[0]["model_call_count"], 2)
        self.assertEqual(costs[0]["reported_total_tokens"], 264)
        self.assertEqual(costs[0]["calls_missing_usage"], 0)
        self.assertTrue(all(event["data"]["executed"] is False for event in events
                            if event["event_type"] == "shadow_action"))

    async def test_memo_failure_partial_empty_and_tool_output_reject_all_branches(self):
        for kind in ("length", "empty", "tool_calls", "error"):
            with self.subTest(kind=kind):
                async def handler(body, phase):
                    if phase == "memo":
                        if kind == "error":
                            return httpx.Response(503, json={"error": {"message": "no memo"}})
                        return httpx.Response(200, json=envelope(
                            "D12", "" if kind == "empty" else MEMO,
                            finish="length" if kind == "length" else "stop",
                            message=tool_message("illegal-memo", "x") if kind == "tool_calls" else None))
                self.handler = handler
                with self.assertRaisesRegex(SharedMemoError, "did not complete") as failure:
                    await self.memo()
                self.assertGreaterEqual(failure.exception.cost["elapsed_seconds"], 0)
                self.assertEqual(failure.exception.cost["status_code"], 503 if kind == "error" else 200)
                self.assertEqual(failure.exception.cost["usage"],
                                 {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None}
                                 if kind == "error" else
                                 {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132})
        self.assertEqual(len(self.phases("memo")), 4)
        self.assertFalse(self.phases("review"))
        self.assertFalse(self.phases("executor"))

    async def test_failed_memo_cost_sanitizes_untrusted_usage_and_finish_reason(self):
        canary = "PRIVATE_FAILED_MEMO_CONTENT"

        async def handler(body, phase):
            if phase == "memo":
                payload = envelope("D12", canary, finish=canary)
                payload["usage"] = {"prompt_tokens": 23, "completion_tokens": True,
                                    "total_tokens": canary, canary: 42}
                return httpx.Response(200, json=payload)
        self.handler = handler
        with self.assertRaises(SharedMemoError) as failure:
            await self.memo()
        self.assertEqual(failure.exception.cost["usage"],
                         {"prompt_tokens": 23, "completion_tokens": None, "total_tokens": None})
        self.assertIsNone(failure.exception.cost["finish_reason"])
        self.assertNotIn(canary, json.dumps(failure.exception.cost))
        self.assertEqual(len(self.phases("memo")), 1)

    async def test_configuration_and_task_state_round_trip_are_detached_and_rebased(self):
        task = self.identity.internal_task_id
        self.source._initial_panel_tasks.add(task)
        self.source._soft_stall_intervened_tasks.add(task)
        self.source._last_soft_stall_round[task] = 16
        self.source._hard_episode_by_task[task] = EpisodeState(
            "same-episode", "saved guidance", ("hypothesis",), True, True, True)
        self.source.coordinator.call_key_ledger.consume_once("a" * 64)
        self.source.request_count = 41
        raw = self.request["messages"]
        compact = [*raw[:3], {"role": "system", "content": "FROZEN COMPACT"}, *raw[-2:]]
        self.source._compact_checkpoints.save_build(task, raw, compact, {"preserved_recent_messages": 2})
        prior_key = tuple(str(uuid4()) for _ in range(3))
        prior_key += (str(uuid5(UUID(prior_key[2]), self.identity.external_task_id)),)
        self.source.coordination_observer.histories[prior_key] = {
            "requests": 7, "collaborations": 2, "experts": {"D16": 1}, "tokens": 18,
            "missing_usage": 0, "model_errors": 0, "length": 1}
        self.state = export_task_state(self.source, self.identity)
        before = deepcopy(self.state)
        clone = make_base(self.configuration, self.directory / "clone.jsonl", self.client)
        new_identity = GenericTaskIdentity("new-attempt", "new-attempt", "metadata.task_id")
        restore_task_state(clone, self.state, new_identity)
        self.assertEqual(clone.request_count, 41)
        self.assertIn("new-attempt", clone._initial_panel_tasks)
        self.assertIn("new-attempt", clone._soft_stall_intervened_tasks)
        self.assertEqual(clone._last_soft_stall_round["new-attempt"], 16)
        self.assertEqual(asdict(clone._hard_episode_by_task["new-attempt"]),
                         asdict(self.source._hard_episode_by_task[task]))
        self.assertFalse(clone.coordinator.call_key_ledger.consume_once("a" * 64))
        self.assertEqual(clone._compact_checkpoints.get("new-attempt").task_id, "new-attempt")
        memo = await self.memo()
        memo_input = json.loads(self.phases("memo")[-1]["body"]["messages"][1]["content"])
        self.assertEqual(memo_input["execution_record"], compact)
        session = self.session(memo)
        await session.complete(self.request)
        executor = self.phases("executor")[-1]["body"]
        self.assertIn("FROZEN COMPACT", text_content(executor["messages"][0]))
        receipt = session.receipt()
        self.assertEqual(receipt["observer_prior_state"], "rebased")
        self.assertEqual(receipt["request_index"], 1)
        self.assertEqual(receipt["prior_orchestrator_request_count"], 41)
        path = Path(receipt["sidecar_path"]).with_name(Path(receipt["sidecar_path"]).name.replace(".assignment.jsonl", ".jsonl"))
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for event in events:
            Event.model_validate(event)
        decision = next(e["data"]["features"] for e in events if e["event_type"] == "decision_state")
        self.assertEqual(decision["prior_completed_requests"], 7)
        self.assertEqual(self.state, before)
        await clone.aclose()

    async def test_authorization_and_frozen_memo_reference_are_required(self):
        memo = await self.memo()
        for authorization in (None, True, {"authorized_isolated_research": True}, object(),
                              object.__new__(IsolatedAuthorization)):
            with self.assertRaises(PermissionError):
                self.session(memo, authorization=authorization)
        with self.assertRaises(PermissionError):
            IsolatedAuthorization()
        assignment = self.assignment(memo)
        assignment.memo_id = uuid4()
        with self.assertRaisesRegex(ValueError, "frozen shared Memo"):
            self.session(memo, assignment=assignment)

    async def test_first_request_rejects_sampling_tools_history_or_control_changes(self):
        memo = await self.memo()
        session = self.session(memo)
        changes = [dict(temperature=.99), dict(tools=[]), dict(tool_choice="none"),
                   dict(messages=[{"role": "user", "content": "another task"}]),
                   dict(metadata={"task_id": "opaque-new", "moa": {"mode": "always"}}),
                   dict(metadata={"task_id": "opaque-new", "moa": {"enabled": False}})]
        for change in changes:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    await session.complete({**deepcopy(self.request), **change})
                self.assertFalse(session.receipt()["consumed"])
                self.assertTrue(session.receipt()["protocol_errors"])
        body = deepcopy(self.request)
        body["metadata"]["task_id"] = "opaque-rebased-task"
        body["metadata"]["collective_scope"] = {"run_id": "untrusted-opaque"}
        await session.complete(body)
        self.assertTrue(session.receipt()["consumed"])
        self.assertIn("target_request_mismatch", session.receipt()["protocol_errors"])
        self.assertIn("explicit_collaboration_disabled", session.receipt()["protocol_errors"])

    async def test_followup_freezes_tools_sampling_model_and_budget(self):
        memo = await self.memo()
        session = self.session(memo)
        await session.complete(self.request)
        calls_before = len(self.calls)
        for change in ({"temperature": .99}, {"tools": []}, {"model": "different-model"},
                       {"max_tokens": 3000}, {"tool_choice": "none"},
                       {"metadata": {"moa": {"mode": "auto", "hard_stall": True}}}):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    await session.complete({**deepcopy(self.request), **change})
                self.assertIn("followup_request_invariant_mismatch", session.receipt()["protocol_errors"])
        self.assertEqual(len(self.calls), calls_before)
        followup = deepcopy(self.request)
        followup["messages"].append({"role": "user", "content": "Continue with the same settings."})
        followup["metadata"]["task_id"] = "another-opaque-task-id"
        followup["metadata"]["moa"]["mode"] = "always"
        await session.complete(followup)
        self.assertEqual(session.receipt()["completed_session_requests"], 2)
        self.assertTrue(session.receipt()["protocol_errors"])

    async def test_failure_retry_and_followup_never_repeat_assignment(self):
        memo = await self.memo()

        async def handler(body, phase):
            if phase == "executor" and len(self.phases("executor")) == 1:
                return httpx.Response(503, json={"error": {"message": "retryable failure"}})
        self.handler = handler
        session = self.session(memo, "D13_ONLY")
        self.assertEqual((await session.complete(self.request)).status_code, 503)
        await session.complete(self.request)
        followup = deepcopy(self.request)
        followup["messages"].append({"role": "user", "content": "Continue the same task."})
        followup["metadata"]["moa"]["mode"] = "always"
        await session.complete(followup)
        self.assertEqual(len(self.phases("review")), 1)
        self.assertEqual(len(self.phases("memo")), 1)
        self.assertEqual(session.receipt()["completed_session_requests"], 3)
        self.assertEqual(session._orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])
        self.assertEqual(session._orchestrator.analyst_deadline_seconds, 120)

    async def test_followup_auto_uses_original_profiles_and_new_normal_memo(self):
        self.configuration["proposal_review_profiles"]["reviewers"]["D16"]["enabled"] = False
        memo = await self.memo()
        session = self.session(memo, "D16_ONLY")
        await session.complete(self.request)
        followup = deepcopy(self.request)
        for index in range(16):
            followup["messages"].extend([
                tool_message(f"followup-{index}", f"new-setting-{index}"),
                {"role": "tool", "tool_call_id": f"followup-{index}", "name": "inspect",
                 "content": f"new-observation-{index}"}])
        await session.complete(followup)
        self.assertEqual([c["body"]["model"] for c in self.phases("review")], ["D16", "D9", "D13"])
        self.assertEqual(len(self.phases("memo")), 2)
        self.assertEqual([c["actor"] for c in session.receipt()["dispatch"]], ["D16"])
        self.assertEqual(session._orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])

    async def test_target_assignment_is_claimed_before_first_await_and_serialized(self):
        memo = await self.memo()
        entered, release = asyncio.Event(), asyncio.Event()

        async def sink(event):
            if event["data"].get("stage") == "request_accepted":
                entered.set()
                await release.wait()
        session = self.session(memo)
        first = asyncio.create_task(session.complete(self.request, sink))
        await asyncio.wait_for(entered.wait(), 1)
        second = asyncio.create_task(session.complete(self.request))
        await asyncio.sleep(0)
        self.assertFalse(self.phases("executor"))
        release.set()
        await asyncio.gather(first, second)
        self.assertEqual(len(self.phases("review")), 1)
        self.assertEqual(session.receipt()["completed_session_requests"], 2)

    async def test_cancellation_retains_dispatch_but_never_reassigns(self):
        memo = await self.memo()
        entered = asyncio.Event()

        async def handler(body, phase):
            if phase == "review":
                entered.set()
                await asyncio.Event().wait()
        self.handler = handler
        session = self.session(memo)
        task = asyncio.create_task(session.complete(self.request))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(session.receipt()["consumed"])
        self.assertEqual(session.receipt()["dispatch"][0]["actor"], "D16")
        self.handler = None
        await session.complete(self.request)
        self.assertEqual(len(self.phases("review")), 1)

    async def test_each_arm_receives_only_the_same_residual_duration(self):
        memo = await self.memo()
        memo = SharedMemo.model_validate({**memo.model_dump(mode="json"),
                                         "elapsed_seconds": 119.98, "review_budget_seconds": .02})

        async def handler(body, phase):
            if phase == "review":
                await asyncio.sleep(.08)
        self.handler = handler
        for action in ("D16_ONLY", "D9_ONLY"):
            session = self.session(memo, action)
            await session.complete(self.request)
            self.assertEqual(session.receipt()["candidates"][0]["status"], "timeout")
            self.assertEqual(len(session.receipt()["dispatch"]), 1)
            self.assertLessEqual(self.phases("review")[-1]["timeout"]["read"], .02)
        self.assertEqual(len(self.phases("memo")), 1)

    async def test_zero_residual_budget_still_delivers_shared_memo(self):
        memo = await self.memo()
        memo = SharedMemo.model_validate({**memo.model_dump(mode="json"),
                                         "elapsed_seconds": 120, "review_budget_seconds": 0})
        session = self.session(memo, "FULL_PANEL")
        await session.complete(self.request)
        self.assertFalse(session.receipt()["dispatch"])
        self.assertTrue(all(c["status"] == "timeout" for c in session.receipt()["candidates"]))
        self.assertIn(MEMO, self.executor_guidance())

    async def test_output_contract_recovery_remains_managed(self):
        memo = await self.memo()

        async def handler(body, phase):
            if phase == "executor" and len(self.phases("executor")) == 1:
                return httpx.Response(200, json=envelope("D12", "unfinished", finish="length"))
        self.handler = handler
        session = self.session(memo, "NO_COLLABORATION")
        result = await session.complete(self.request)
        self.assertEqual(result.payload["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(len(self.phases("executor")), 2)
        self.assertEqual(session._orchestrator.output_contract_recovery_count, 1)
        self.assertEqual(len(self.phases("memo")), 1)

    async def test_context_error_compaction_remains_managed_without_reassignment(self):
        self.request["messages"] = history(long=True)
        memo = await self.memo()

        async def handler(body, phase):
            if phase == "executor" and len(self.phases("executor")) <= 2:
                return httpx.Response(400, json={"error": {
                    "type": "context_length_exceeded", "message": "maximum context length exceeded"}})
        self.handler = handler
        session = self.session(memo, "D9_ONLY")
        await session.complete(self.request)
        self.assertTrue(self.phases("compact"))
        self.assertEqual(len(self.phases("review")), 1)
        self.assertEqual(len(self.phases("memo")), 1)
        self.assertEqual(session._orchestrator.compact_build_count, 1)

    async def test_session_freezes_assignment_memo_and_inputs(self):
        memo = await self.memo()
        assignment = self.assignment(memo)
        session = self.session(memo, assignment=assignment)
        expected = deepcopy(self.configuration["proposal_review_profiles"])
        memo.content = "MUTATED EXTERNAL MEMO"
        assignment.members[:] = ["D13"]
        self.configuration["proposal_review_profiles"]["reviewers"]["D16"]["temperature"] = .99
        await session.complete(self.request)
        self.assertEqual([c["actor"] for c in session.receipt()["dispatch"]], ["D16"])
        self.assertEqual(session._orchestrator.proposal_review_profiles, expected)
        self.assertIn(MEMO, self.executor_guidance())
        self.assertNotIn("MUTATED EXTERNAL MEMO", self.executor_guidance())


if __name__ == "__main__":
    unittest.main()
