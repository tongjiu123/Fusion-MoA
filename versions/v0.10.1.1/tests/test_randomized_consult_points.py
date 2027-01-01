"""CPU-only checks for the preregistered Route-A consult-point schedule."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from uuid import uuid4

import httpx

from collective_context import VIEW_MODES
from collective_research.contracts import ACTIONS
from controlled_intervention.session import export_configuration
from core_parity_probe import ACTORS, MEMO, OPINIONS, SAMPLING, TOOLS, envelope, tool_message, text_content
from randomized_trial.controller import CONSULT_SCHEDULE_VERSION, TrialController
from randomized_trial.protocol import phase_costs, register
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint


def schedule(action, ordinals, views=None):
    views = views or [None]*len(ordinals)
    return [{"point_index": k, "task_request_index": r, "action": action, "context_view": v}
            for k, (r, v) in enumerate(zip(ordinals, views))]


class ConsultPointControllerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fusion-consult-points-")
        self.root = Path(self.temp.name)
        self.calls, self.controllers = [], []
        self.handler = None
        self.executor_count = 0
        self.active = None

        async def transport(request):
            body = json.loads(request.content)
            system = text_content(body["messages"][0])
            phase = "memo" if "[MOA internal Current Action Memo" in system else "review" if body["model"] in ACTORS else "executor"
            orchestrator = self.active._orchestrator if self.active is not None else None
            # What the orchestrator holds while this exact model call is issued.
            self.calls.append({"phase": phase, "body": body,
                "arrival": self.active._arrivals if self.active is not None else None,
                "override": getattr(orchestrator, "_context_view_override", None),
                "annotation": deepcopy(getattr(orchestrator, "_consult_annotation", None)),
                "enabled": {a: p.get("enabled") for a, p in orchestrator.proposal_review_profiles["reviewers"].items()}
                           if orchestrator is not None else None})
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
            run_id="consult-points-fixture", trace_path=self.root/"source.jsonl", client=self.client,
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

    def controller(self, action="D16_D9", points=None, *, configuration=None, assignment=None, **kwargs):
        if assignment is None:
            assignment = {key: str(uuid4()) for key in ("run_id", "trial_id", "attempt_id", "task_id", "assignment_id")}
            assignment.update(action=action, members=list(ACTIONS[action]), target_external_request=2)
            if points is not None:
                assignment["consult_points"] = points
        output = self.root / assignment["attempt_id"]
        kwargs.setdefault("deadline", time.monotonic()+900)
        controller = TrialController(configuration or self.configuration, assignment, output/"trace.jsonl",
            output/"observation.jsonl", output, client=self.client, **kwargs)
        self.controllers.append(controller)
        self.active = controller
        body = {"model": "fusion-fixture", "metadata": {"task_id": assignment["task_id"]},
                "messages": [{"role": "system", "content": "Preserve current work."},
                             {"role": "user", "content": "Inspect the current setting."}],
                "tools": deepcopy(TOOLS), "stream": False, "max_tokens": 2048, **deepcopy(SAMPLING)}
        return controller, body, output

    @staticmethod
    def next_request(body, result, observation=None):
        body = deepcopy(body)
        message = deepcopy(result.payload["choices"][0]["message"])
        body["messages"].append(message)
        for call in message.get("tool_calls") or []:
            body["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                     "content": observation or f"observed-{call['id']}"})
        return body

    async def run_requests(self, controller, body, count, observation=None):
        """Distinct tool-bearing requests, each carrying the previous completed exchange."""
        bodies, request = [], body
        for index in range(count):
            bodies.append(request)
            result = await controller.complete(request)
            request = self.next_request(request, result, observation)
        return bodies, request

    @staticmethod
    def repeating_executor(distinct):
        """D12 repeats one exact action from executor call ``distinct + 1`` on."""
        count = [0]
        async def handler(body, phase):
            if phase == "executor":
                count[0] += 1
                key = f"setting-{count[0]}" if count[0] <= distinct else "same"
                return httpx.Response(200, json=envelope("D12", finish="tool_calls",
                    message=tool_message(f"call-{count[0]}", key)))
        return handler

    def guided(self, arrival):
        """Whether each D12 executor call of one arrival carried consult guidance."""
        return [any("[MOA D12 proposal" in text_content(m) for m in c["body"]["messages"] if m.get("role") == "system")
                for c in self.calls if c["phase"] == "executor" and c["arrival"] == arrival]

    def per_request(self, start=0):
        """Model calls grouped by external request (one executor call closes each)."""
        groups, current = [], []
        for call in self.calls[start:]:
            current.append(call)
            if call["phase"] == "executor":
                groups.append(current)
                current = []
        return groups

    async def test_schedule_forces_one_consult_per_point_and_inherits_elsewhere(self):
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 4, 6]))
        reviewers = deepcopy(self.configuration["proposal_review_profiles"])
        await self.run_requests(controller, body, 7)
        receipt = controller.receipt()
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]],
                         ["initial_panel", "always", "auto", "always", "auto", "always", "auto"])
        self.assertEqual([r["consult_point_index"] for r in receipt["requests"]], [None, 0, None, 1, None, 2, None])
        groups = self.per_request()
        self.assertEqual(len(groups), 7)
        self.assertEqual([[c["body"]["model"] for c in g if c["phase"] == "review"] for g in groups],
                         [list(ACTORS), ["D16", "D9"], [], ["D16", "D9"], [], ["D16", "D9"], []])
        self.assertEqual([sum(c["phase"] == "memo" for c in g) for g in groups], [1, 1, 0, 1, 0, 1, 0])
        # Member flags change only during point consults; the prefix panel is the source profile.
        for index, group in enumerate(groups):
            for call in group:
                if call["phase"] == "memo":
                    expected = ({a: True for a in ACTORS} if index == 0
                                else {"D16": True, "D9": True, "D13": False})
                    self.assertEqual(call["enabled"], expected)
        self.assertEqual(controller._orchestrator.proposal_review_profiles, reviewers)
        self.assertIsNone(controller._orchestrator._context_view_override)
        self.assertIsNone(controller._orchestrator._consult_annotation)
        self.assertEqual(receipt["consult_schedule_version"], CONSULT_SCHEDULE_VERSION)
        self.assertEqual(receipt["external_task_requests"], 7)
        for k, (point, ordinal) in enumerate(zip(receipt["consult_points"], (2, 4, 6))):
            self.assertEqual((point["point_index"], point["task_request_index"]), (k, ordinal))
            self.assertEqual((point["status"], point["attempted"], point["consumed"]), ("consulted", True, True))
            self.assertEqual(point["arrival_index"], ordinal)
            self.assertEqual([c["actor"] for c in point["dispatch"]], ["D16", "D9"])
            self.assertEqual(sum(c["purpose"] == "memo" for c in point["calls"]), 1)
            self.assertEqual(point["detail"]["delivered_packet"]["consult_memo"], MEMO)
            self.assertEqual(point["detail"]["expert_context"]["assignment_source"], "source_profile")
            # No stall on this trajectory: nothing to seed, nothing reused.
            self.assertEqual((point["stall_admitted"], point["stall_reason"], point["episode_reused"],
                              point["episode_guidance_stored"]), (False, "no_structural_stall", False, False))
        # Legacy fields describe the first point exactly as before.
        first = receipt["consult_points"][0]
        self.assertEqual((receipt["target_status"], receipt["target_attempted"], receipt["consult_consumed"]),
                         ("consulted", True, True))
        self.assertEqual(receipt["target_request_index"], 2)
        self.assertEqual(receipt["target_detail"], first["detail"])
        self.assertEqual(receipt["target_calls"], first["calls"])
        self.assertEqual(receipt["dispatch"], first["dispatch"])

    async def test_point_views_reach_orchestrator_only_for_their_consult(self):
        configuration = deepcopy(self.configuration)
        configuration["proposal_review_profiles"]["research_capture"] = {"expert_io": True}
        points = schedule("D16_D9", [2, 4, 6], [None, "full_history", "static_shards"])
        controller, body, output = self.controller("D16_D9", points, configuration=configuration)
        await self.run_requests(controller, body, 7)
        memos = [c for c in self.calls if c["phase"] == "memo"]
        self.assertEqual([c["override"] for c in memos], [None, None, "full_history", "static_shards"])
        self.assertIsNone(memos[0]["annotation"])
        assignment_id = controller._assignment["assignment_id"]
        self.assertEqual([c["annotation"] for c in memos[1:]], [
            {"point_index": k, "task_request_index": r, "assigned_action": "D16_D9",
             "assignment_id": assignment_id, "context_view": v}
            for k, (r, v) in enumerate(zip((2, 4, 6), (None, "full_history", "static_shards")))])
        # Expert calls of a point consult see the same override; executor calls never do.
        self.assertTrue(all(c["override"] is None and c["annotation"] is None
                            for c in self.calls if c["phase"] == "executor"))
        self.assertEqual({c["override"] for c in self.calls if c["phase"] == "review"},
                         {None, "full_history", "static_shards"})
        self.assertIsNone(controller._orchestrator._context_view_override)
        self.assertIsNone(controller._orchestrator._consult_annotation)
        contexts = [p["detail"]["expert_context"] for p in controller.receipt()["consult_points"]]
        self.assertEqual([(c["mode"], c["requested_mode"], c["assignment_source"], c["fallback_error"]) for c in contexts], [
            ("candidate_packet", "candidate_packet", "source_profile", None),
            ("full_history", "full_history", "controller_point", None),
            ("static_shards", "static_shards", "controller_point", None)])
        # The private capture carries the annotation of exactly its own consult.
        records = [json.loads(line) for line in (output/"expert-io.jsonl").read_text().splitlines()]
        self.assertEqual([r["annotation"] for r in records], [m["annotation"] for m in memos])
        self.assertEqual([r["expert_context"]["requested_mode"] for r in records],
                         ["candidate_packet", "candidate_packet", "full_history", "static_shards"])

    async def test_ineligible_point_is_recorded_not_shifted(self):
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 4]))
        prefix = await controller.complete(body)
        second = deepcopy(body)
        second["messages"].append({"role": "user", "content": "Another instruction, without tool results."})
        result = await controller.complete(second)
        request = self.next_request(second, result)
        for _ in range(3):
            result = await controller.complete(request)
            request = self.next_request(request, result)
        receipt = controller.receipt()
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]],
                         ["initial_panel", "auto", "auto", "always", "auto"])
        first, later = receipt["consult_points"]
        self.assertEqual((first["status"], first["attempted"], first["consumed"]),
                         ("ineligible_no_completed_exchange", False, False))
        self.assertEqual(first["arrival_index"], 2)
        self.assertIsNone(first["observer_request_id"])
        self.assertEqual((first["detail"], first["calls"], first["dispatch"]), ({}, [], []))
        self.assertEqual(receipt["target_status"], "ineligible_second_request_no_completed_exchange")
        self.assertFalse(receipt["consult_consumed"])
        self.assertIsNone(receipt["target_request_index"])
        self.assertEqual(later["status"], "consulted")
        self.assertEqual([c["actor"] for c in later["dispatch"]], ["D16", "D9"])
        self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), 2)

        # An ineligible later point is not moved to the next request either.
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 3]))
        bodies, request = await self.run_requests(controller, body, 2)
        third = deepcopy(request)
        third["messages"] = [m for m in third["messages"] if m.get("role") != "tool"]
        third["messages"].append({"role": "user", "content": "Continue without the observation."})
        result = await controller.complete(third)
        await controller.complete(self.next_request(third, result))
        receipt = controller.receipt()
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]], ["initial_panel", "always", "auto", "auto"])
        self.assertEqual([p["status"] for p in receipt["consult_points"]],
                         ["consulted", "ineligible_no_completed_exchange"])

    async def test_retry_of_point_request_does_not_consume_again(self):
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 4]))
        bodies, request = await self.run_requests(controller, body, 4)
        memo_count = len([c for c in self.calls if c["phase"] == "memo"])
        await controller.complete(bodies[3])
        receipt = controller.receipt()
        self.assertEqual(receipt["external_task_requests"], 4)
        self.assertEqual(receipt["requests"][4]["retry_of_previous_task_request"], True)
        self.assertEqual(receipt["requests"][4]["execution_mode"], "auto")
        self.assertIsNone(receipt["requests"][4]["consult_point_index"])
        # A non-consecutive resend of an earlier point request is a new ordinal
        # under the registered counting rule; it never reopens that point.
        await controller.complete(bodies[1])
        receipt = controller.receipt()
        self.assertEqual(receipt["external_task_requests"], 5)
        self.assertEqual((receipt["requests"][5]["execution_mode"], receipt["requests"][5]["consult_point_index"]),
                         ("auto", None))
        self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), memo_count)
        self.assertEqual([len(p["dispatch"]) for p in receipt["consult_points"]], [2, 2])
        self.assertEqual([p["arrival_index"] for p in receipt["consult_points"]], [2, 4])

    async def test_cancelled_point_consult_is_consumed_and_restored(self):
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 4], [None, "full_history"]))
        bodies, request = await self.run_requests(controller, body, 3)
        entered = asyncio.Event()
        async def wait_memo(body, phase):
            if phase == "memo":
                entered.set()
                await asyncio.Event().wait()
        self.handler = wait_memo
        task = asyncio.create_task(controller.complete(request))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.handler = None
        orchestrator = controller._orchestrator
        self.assertIsNone(orchestrator._context_view_override)
        self.assertIsNone(orchestrator._consult_annotation)
        self.assertEqual(orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])
        memo_count = len([c for c in self.calls if c["phase"] == "memo"])
        await controller.complete(request)
        self.assertEqual(len([c for c in self.calls if c["phase"] == "memo"]), memo_count)
        point = controller.receipt()["consult_points"][1]
        self.assertTrue(point["consumed"])
        self.assertEqual(point["detail"]["status"], "cancelled")
        self.assertEqual(controller.receipt()["requests"][-1]["execution_mode"], "auto")

    async def test_no_collaboration_schedule_keeps_memo_without_experts(self):
        controller, body, _ = self.controller("NO_COLLABORATION", schedule("NO_COLLABORATION", [2, 4, 6]))
        await self.run_requests(controller, body, 7)
        groups = self.per_request()
        self.assertEqual([[c["body"]["model"] for c in g if c["phase"] == "review"] for g in groups],
                         [list(ACTORS), [], [], [], [], [], []])
        self.assertEqual([sum(c["phase"] == "memo" for c in g) for g in groups], [1, 1, 0, 1, 0, 1, 0])
        receipt = controller.receipt()
        for point in receipt["consult_points"]:
            self.assertEqual(point["status"], "consulted")
            self.assertEqual(point["dispatch"], [])
            self.assertEqual([c["purpose"] for c in point["calls"] if c.get("dispatched")], ["memo"])
            self.assertEqual(point["detail"]["delivered_packet"]["consult_memo"], MEMO)
        self.assertEqual(controller._orchestrator.proposal_review_profiles, self.configuration["proposal_review_profiles"])

    async def test_observer_ids_join_points_to_observations(self):
        controller, body, output = self.controller("D16_D9", schedule("D16_D9", [2, 4]))
        await self.run_requests(controller, body, 5)
        events = [json.loads(line) for line in (output/"observation.jsonl").read_text().splitlines()]
        decisions = {e["request_id"]: e for e in events if e["event_type"] == "decision_state"}
        self.assertEqual(len(decisions), 5)
        ordered = [e["request_id"] for e in events if e["event_type"] == "decision_state"]
        points = controller.receipt()["consult_points"]
        self.assertEqual(len({p["observer_request_id"] for p in points}), 2)
        for point in points:
            event = decisions[point["observer_request_id"]]
            self.assertEqual(event["decision_id"], point["observer_decision_id"])
            # Serial requests: the k-th decision belongs to the k-th arrival.
            self.assertEqual(ordered.index(point["observer_request_id"]) + 1, point["arrival_index"])
            reviews = {e["data"].get("actor") for e in events if e["request_id"] == point["observer_request_id"]
                       and e["event_type"] == "expert_completion"}
            self.assertEqual(reviews, {"D16", "D9"})

    async def test_legacy_assignment_without_schedule_is_single_target(self):
        controller, body, _ = self.controller("D9_ONLY")
        await self.run_requests(controller, body, 4)
        receipt = controller.receipt()
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]], ["initial_panel", "always", "auto", "auto"])
        self.assertEqual(len(receipt["consult_points"]), 1)
        point = receipt["consult_points"][0]
        self.assertEqual((point["task_request_index"], point["action"], point["context_view"], point["status"]),
                         (2, "D9_ONLY", None, "consulted"))
        self.assertEqual(receipt["dispatch"], point["dispatch"])
        self.assertEqual([c["actor"] for c in receipt["dispatch"]], ["D9"])
        await controller.aclose()
        self.assertEqual(controller.receipt()["target_status"], "consulted")

    async def test_unreached_points_are_reported_not_reached(self):
        controller, body, _ = self.controller("D16_D9", schedule("D16_D9", [2, 9]))
        await self.run_requests(controller, body, 3)
        await controller.aclose()
        points = controller.receipt()["consult_points"]
        self.assertEqual([p["status"] for p in points], ["consulted", "not_reached"])
        self.assertEqual((points[1]["arrival_index"], points[1]["observer_request_id"]), (None, None))
        self.assertNotIn("reward", controller.receipt())

    async def test_registered_schedule_drives_controller(self):
        spec = json.loads((Path(__file__).resolve().parents[1]/"config/m2b1-route-a.preregistered.template.json").read_text())
        spec.update(consult_points=[2, 3], consult_point_views=["static_shards", None],
                    condition="m2c1_fixture", estimand="fixture estimand")
        registration = register(spec)
        assigned = next(a for a in registration["attempts"] if a["action"] == "D16_ONLY")
        controller, body, _ = self.controller(assignment=assigned)
        await self.run_requests(controller, body, 4)
        receipt = controller.receipt()
        self.assertEqual(receipt["assignment"], assigned)
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]], ["initial_panel", "always", "always", "auto"])
        self.assertEqual([[c["actor"] for c in p["dispatch"]] for p in receipt["consult_points"]], [["D16"], ["D16"]])
        self.assertEqual([p["detail"]["expert_context"]["requested_mode"] for p in receipt["consult_points"]],
                         ["static_shards", "candidate_packet"])

    async def test_forced_point_on_hard_stall_keeps_its_guidance_for_the_stall(self):
        """Review F1: a point landing on a new hard stall used to leave empty episode guidance."""
        observed = {}
        for ordinals in ([2], [2, 9]):
            self.calls.clear()
            self.handler = self.repeating_executor(6)  # D12 repeats from call 7: stall detected at request 9
            controller, body, output = self.controller("D16_D9", schedule("D16_D9", ordinals))
            await self.run_requests(controller, body, 11, observation="identical observation")
            trace = [json.loads(line) for line in (output/"trace.jsonl").read_text().splitlines()]
            self.assertEqual(trace[8]["stall_reason"], "repeated_action_observation")
            observed[len(ordinals)] = [(trace[n-1]["mode"], trace[n-1]["panel_reused"], trace[n-1]["analyst"]["status"],
                                        self.guided(n)) for n in (10, 11)]
            self.handler = None
        # Later requests of the stall reuse guidance exactly as after the reactive consult (no point at 9).
        expected = [("proposal_review_execute", True, "episode_guidance_reused", [True])]*2
        self.assertEqual(observed[1], expected)
        self.assertEqual(observed[2], expected)
        receipt = controller.receipt()
        self.assertEqual([r["execution_mode"] for r in receipt["requests"]][8:], ["always", "auto", "auto"])
        point = receipt["consult_points"][1]
        self.assertEqual((point["status"], point["consumed"], point["stall_admitted"], point["stall_reason"],
                          point["episode_reused"], point["episode_guidance_stored"]),
                         ("consulted", True, True, "repeated_action_observation", False, True))
        episode, = controller._orchestrator._hard_episode_by_task.values()
        self.assertEqual(episode.guidance, point["detail"]["guidance"])
        self.assertNotIn("D13", [c["actor"] for c in point["dispatch"]])

    async def test_point_inside_an_earlier_stall_keeps_that_stalls_guidance(self):
        """The reverse case: a stall admitted reactively before a point keeps its own guidance."""
        self.handler = self.repeating_executor(6)
        controller, body, output = self.controller("D16_D9", schedule("D16_D9", [2, 10]))
        _, request = await self.run_requests(controller, body, 9, observation="identical observation")
        episode, = controller._orchestrator._hard_episode_by_task.values()
        reactive = episode.guidance
        self.assertTrue(reactive)
        result = await controller.complete(request)
        await controller.complete(self.next_request(request, result, "identical observation"))
        point = controller.receipt()["consult_points"][1]
        self.assertEqual((point["status"], point["stall_admitted"], point["stall_reason"], point["episode_reused"],
                          point["episode_guidance_stored"]),
                         ("consulted", True, "repeated_action_observation", True, False))
        # The point's own consult reached D12 at request 10; the stall's guidance is unchanged.
        self.assertTrue(point["detail"]["guidance"])
        self.assertNotEqual(point["detail"]["guidance"], reactive)
        self.assertIs(controller._orchestrator._hard_episode_by_task[next(iter(
            controller._orchestrator._hard_episode_by_task))], episode)
        self.assertEqual(episode.guidance, reactive)
        self.assertEqual((self.guided(10), self.guided(11)), ([True], [True]))
        trace = [json.loads(line) for line in (output/"trace.jsonl").read_text().splitlines()]
        self.assertEqual((trace[10]["panel_reused"], trace[10]["analyst"]["status"]), (True, "episode_guidance_reused"))

    async def test_deadline_cut_point_is_finalized_and_costs_stay_associated(self):
        """Review F2 and the in-flight point: a cancelled request must not unassociate all costs."""
        controller, body, output = self.controller("D16_D9", schedule("D16_D9", [2, 4, 6]))
        _, request = await self.run_requests(controller, body, 3)
        async def hang(body, phase):
            if phase == "memo":
                await asyncio.Event().wait()
        self.handler = hang
        # The pinned whole-trial deadline arrives during point 1's Memo.
        controller._deadline = time.monotonic() + 0.2
        with self.assertRaises(TimeoutError):
            await controller.complete(request)
        self.handler = None
        receipt = controller.receipt()
        point = receipt["consult_points"][1]
        self.assertEqual((point["status"], point["attempted"], point["consumed"], point["detail"]["status"]),
                         ("cancelled", True, True, "cancelled"))
        self.assertEqual((receipt["requests"][-1]["status"], receipt["errors"]), ("cancelled", ["agent_deadline_exhausted"]))
        self.assertEqual(receipt["consult_points"][2]["status"], "not_reached_yet")
        await controller.aclose()
        final = json.loads((output/"controller-receipts.jsonl").read_text().splitlines()[-1])
        self.assertEqual([(p["status"], p["consumed"]) for p in final["consult_points"]],
                         [("consulted", True), ("cancelled", True), ("not_reached", False)])
        self.assertEqual(final["target_status"], "consulted")
        events = [json.loads(line) for line in (output/"observation.jsonl").read_text().splitlines()]
        # The cancelled request still emitted its decision_state.
        self.assertEqual(sum(e["event_type"] == "decision_state" for e in events), 4)
        costs = phase_costs(final, events)
        self.assertEqual(costs["status"], "associated_by_completed_serial_requests")
        phases = costs["phases"]
        self.assertEqual({k: (v["request_count"], v["memo_calls"], v["expert_calls"]) for k, v in phases.items()},
                         {"prefix": (1, 1, 3), "target": (1, 1, 2), "followup": (1, 0, 0), "other": (0, 0, 0)})
        self.assertEqual([(p["consult_point_index"], p["request_count"], p["memo_calls"], p["expert_calls"])
                          for p in phases["target"]["by_consult_point"]], [(0, 1, 1, 2)])

    async def test_points_are_split_in_costs_and_an_errored_point_is_final(self):
        controller, body, output = self.controller("D16_ONLY", schedule("D16_ONLY", [2, 4, 5]))
        _, request = await self.run_requests(controller, body, 4)
        async def lost(*args, **kwargs):
            raise RuntimeError("fixture D12 transport loss after the consult")
        controller._orchestrator._call_executor = lost
        with self.assertRaises(RuntimeError):
            await controller.complete(request)
        del controller._orchestrator._call_executor
        await controller.aclose()
        final = json.loads((output/"controller-receipts.jsonl").read_text().splitlines()[-1])
        self.assertEqual([(p["status"], p["consumed"]) for p in final["consult_points"]],
                         [("consulted", True), ("consulted", True), ("error", True)])
        self.assertEqual(final["requests"][-1]["status"], "error")
        events = [json.loads(line) for line in (output/"observation.jsonl").read_text().splitlines()]
        self.assertEqual([e["data"]["status"] for e in events if e["event_type"] == "request_end"],
                         ["returned"]*4 + ["error"])
        costs = phase_costs(final, events)
        self.assertEqual(costs["status"], "associated_by_completed_serial_requests")
        split = costs["phases"]["target"]["by_consult_point"]
        self.assertEqual([(p["consult_point_index"], p["request_count"], p["memo_calls"], p["expert_calls"])
                          for p in split], [(0, 1, 1, 1), (1, 1, 1, 1)])
        self.assertEqual(costs["phases"]["target"]["request_count"], 2)

    def test_controller_rejects_invalid_schedules_before_any_request(self):
        base = {key: str(uuid4()) for key in ("run_id", "trial_id", "attempt_id", "task_id")}
        base.update(action="D16_D9")
        good = schedule("D16_D9", [2, 4])
        invalid = [
            [], schedule("D16_D9", [3, 4]), schedule("D16_D9", [2, 2]), schedule("D16_D9", [2, 4])[::-1],
            schedule("D16_D9", [2, "4"]), schedule("D16_D9", [2, 4.0]), schedule("D16_D9", [2, True]),
            schedule("D16_D9", [2, 4], [None, "raw"]), schedule("D16_D9", [2, 4], [None, "Full-History"]),
            schedule("UNKNOWN", [2]), [{**good[0], "point_index": 1}, good[1]],
            [{**good[0], "extra": 1}, good[1]], [{k: v for k, v in good[0].items() if k != "context_view"}], "2",
        ]
        for points in invalid:
            with self.subTest(points=points), self.assertRaises(ValueError):
                TrialController(self.configuration, {**base, "consult_points": points},
                                self.root/"bad.jsonl", self.root/"bad-observation.jsonl", self.root/"bad",
                                client=self.client, deadline=time.monotonic()+900)
        for extra in ({"target_external_request": 3}, {"consult_schedule_version": "consult_points.v0"}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                TrialController(self.configuration, {**base, **extra}, self.root/"bad.jsonl",
                                self.root/"bad-observation.jsonl", self.root/"bad",
                                client=self.client, deadline=time.monotonic()+900)
        self.assertFalse((self.root/"bad").exists())
        self.assertFalse(self.calls)


class ConsultPointRegistrationTests(unittest.TestCase):
    def config(self, **changes):
        spec = json.loads((Path(__file__).resolve().parents[1]/"config/m2b1-route-a.preregistered.template.json").read_text())
        spec.update(changes)
        return spec

    def test_default_schedule_is_legacy_single_target(self):
        for spec in (self.config(), self.config(consult_points=None, consult_point_views=None)):
            registration = register(spec)
            self.assertEqual(registration["consult_points"], [2])
            for attempt in registration["attempts"]:
                self.assertEqual(attempt["target_external_request"], 2)
                self.assertEqual(attempt["consult_schedule_version"], CONSULT_SCHEDULE_VERSION)
                self.assertEqual(attempt["consult_points"], [{"point_index": 0, "task_request_index": 2,
                    "action": attempt["action"], "context_view": None}])
                self.assertIsNone(attempt["condition"])
                self.assertEqual(attempt["estimand"], registration["estimand"])

    def test_schedule_views_condition_and_estimand_are_copied_into_each_attempt(self):
        spec = self.config(consult_points=[2, 9, 18, 27], consult_point_views=[None, "full_history", None, "static_shards"],
                           condition="m2c1_full_history", estimand="whole-trial effect of the expert view")
        registration = register(spec)
        self.assertEqual(registration["protocol"], spec)
        self.assertEqual(sorted(a["action"] for a in registration["attempts"]), sorted(spec["arms"]))
        self.assertEqual((registration["condition"], registration["estimand"]),
                         ("m2c1_full_history", "whole-trial effect of the expert view"))
        for attempt in registration["attempts"]:
            self.assertEqual(attempt["consult_points"], [
                {"point_index": k, "task_request_index": r, "action": attempt["action"], "context_view": v}
                for k, (r, v) in enumerate(zip(spec["consult_points"], spec["consult_point_views"]))])
            self.assertEqual((attempt["condition"], attempt["estimand"], attempt["target_external_request"]),
                             ("m2c1_full_history", "whole-trial effect of the expert view", 2))
        # The schedule changes neither the allocation nor the legacy fields.
        legacy = register(self.config())
        self.assertEqual([a["action"] for a in legacy["attempts"]], [a["action"] for a in registration["attempts"]])
        self.assertEqual(set(legacy["attempts"][0]), set(registration["attempts"][0]))

    def test_invalid_schedules_are_rejected(self):
        invalid = [
            {"consult_points": []}, {"consult_points": [4, 6]}, {"consult_points": [2, 2, 4]},
            {"consult_points": [2, 6, 4]}, {"consult_points": [2, "4"]}, {"consult_points": [2, 4.0]},
            {"consult_points": [2, True]}, {"consult_points": 2}, {"consult_points": [1, 2]},
            {"consult_points": [2, 4], "consult_point_views": [None]},
            {"consult_points": [2, 4], "consult_point_views": [None, "raw_history"]},
            {"consult_points": [2, 4], "consult_point_views": [None, "Full-History"]},
            {"consult_points": [2, 4], "consult_point_views": "full_history"},
            {"consult_point_views": [None, None]},
        ]
        for change in invalid:
            with self.subTest(change=change), self.assertRaises(ValueError):
                register(self.config(**change))
        self.assertEqual(set(VIEW_MODES), {"candidate_packet", "full_history", "static_shards"})

    def test_existing_design_checks_still_apply_with_a_schedule(self):
        for change in ({"target_external_request": 3, "consult_points": [3, 4]}, {"automatic_retries": 1},
                       {"attempts": 3}, {"arms": ["NO_COLLABORATION", "NO_COLLABORATION"]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                register(self.config(**{"consult_points": [2, 4], **change}))


if __name__ == "__main__":
    unittest.main()
