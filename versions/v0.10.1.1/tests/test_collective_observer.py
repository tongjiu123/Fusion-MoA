"""Offline observer contracts across default, off and shadow modes.

Each probe runs the local orchestrator in a separate process with mocked HTTP.
Only measured durations may differ between runtime transcripts.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx

from collective_research import observer
from collective_research.contracts import Action, DecisionState, Event
from core_parity_probe import (
    ACTORS, CHILD_VERSION, CONTEXT_VIEW_EVENTS, MEMO, OPINIONS, SAMPLING, SCENARIOS,
    TOOLS, envelope, history, normalize_observations, text_content,
)
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint
from v0948_next.task_identity import resolve_task_identity


ROOT = Path(__file__).resolve().parents[1]
PROBE = Path(__file__).with_name("collective_probe.py")
CANARY = "PRIVATE_COLLECTIVE_CANARY_83f4"
RUN, TRIAL, ATTEMPT, OTHER_ATTEMPT = [str(UUID(int=n)) for n in range(1, 5)]
SCOPE = {"run_id": RUN, "trial_id": TRIAL, "attempt_id": ATTEMPT}


def normalize_runtime(value):
    """The mode comparison masks only measured durations, never body or policy data."""
    if isinstance(value, dict):
        return {key: "<elapsed>" if key == "elapsed_seconds" else normalize_runtime(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_runtime(item) for item in value]
    return value


def event_groups(events):
    grouped = {}
    for event in events:
        Event.model_validate(event)
        grouped.setdefault(event["request_id"], []).append(event)
    return list(grouped.values())


def data_for(events, kind):
    return next(event["data"] for event in events if event["event_type"] == kind)


def body_for(mode="auto", *, task_id="runtime-fixture", scope=SCOPE, disabled=False):
    metadata = {"task_id": task_id, "moa": {"mode": mode}}
    if scope is not None:
        metadata["collective_scope"] = deepcopy(scope)
    if disabled:
        metadata["moa"]["enabled"] = False
    return {"model": "fusion-moa-v0948-general", "messages": history(), "metadata": metadata,
            "tools": deepcopy(TOOLS), "tool_choice": "auto", "parallel_tool_calls": False,
            "max_tokens": 4000, "reasoning_effort": "high", "stream": False, **deepcopy(SAMPLING)}


def phase_for(body):
    system = text_content(body["messages"][0])
    return ("memo" if "[MOA internal Current Action Memo" in system else
            "compact" if "read-only context compactor" in system else
            "review" if body["model"] in ACTORS else "executor")


@asynccontextmanager
async def runtime_case(mode="shadow", *, handler=None, deadline=2, strategy="proposal_review",
                       disabled_actors=(), log_directory=False):
    """Small shared HTTP fixture; the production orchestrator owns every decision."""
    with tempfile.TemporaryDirectory(prefix="fusion-collective-test-") as temporary:
        directory = Path(temporary)
        log_path = directory if log_directory else directory / "collective.jsonl"
        case = SimpleNamespace(requests=[], stream_events=[], log_path=log_path)

        async def upstream(request):
            body = json.loads(request.content)
            phase = phase_for(body)
            case.requests.append({"method": request.method, "url": str(request.url),
                                  "phase": phase, "body": deepcopy(body)})
            if handler is not None:
                response = await handler(case, request, body, phase)
                if response is not None:
                    return response
            content = MEMO if phase == "memo" else OPINIONS.get(body["model"], "Completed.")
            return httpx.Response(200, json=envelope(body["model"], content))

        profiles = {actor: {"max_tokens": 96 + index, "timeout_seconds": 2,
                            "temperature": 0.11 + index / 10,
                            "enabled": actor not in disabled_actors}
                    for index, actor in enumerate(ACTORS)}
        async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
            case.orchestrator = GenericMOAOrchestrator(
                executor=ModelEndpoint("D12", f"https://offline.invalid/{CANARY}/D12/v1"),
                analysts={actor: ModelEndpoint(actor, f"https://offline.invalid/{CANARY}/{actor}/v1")
                          for actor in ACTORS},
                run_id="collective-fixture", trace_path=directory / "trace.jsonl", client=client,
                analyst_deadline_seconds=deadline, analyst_max_tokens=144,
                executor_timeout_seconds=9, executor_max_tokens=2048,
                output_recovery_max_tokens=128, panel_strategy=strategy,
                solver_profiles=profiles,
                proposal_review_profiles={"proposal": {"max_tokens": 192, "temperature": 0.37},
                                          "reviewers": profiles},
                coordination_mode=mode, coordination_log_path=str(log_path),
            )
            case.upstream = upstream

            async def complete(body):
                identity = resolve_task_identity(body["messages"], body.get("metadata"))
                before = deepcopy(body)

                async def sink(event):
                    case.stream_events.append(deepcopy(event))

                result = await case.orchestrator.complete(
                    body, identity=identity, public_model=body["model"], managed=True, stream_sink=sink)
                if body != before:
                    raise AssertionError("observation mutated caller request")
                return asdict(result)

            case.complete = complete
            case.events = lambda: ([json.loads(line) for line in log_path.read_text().splitlines()]
                                   if log_path.is_file() else [])
            try:
                yield case
            finally:
                await case.orchestrator.aclose()


class CollectiveBaselineTests(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.reports = {}
        for mode in ("baseline", "off", "shadow"):
            result = subprocess.run(
                [sys.executable, "-B", str(PROBE), "--root", str(ROOT), "--mode", mode],
                cwd=ROOT, text=True, capture_output=True, timeout=30, check=False)
            if result.returncode:
                raise AssertionError(f"{mode} probe failed: {result.stderr}\n{result.stdout}")
            cls.reports[mode] = json.loads(result.stdout)

    def test_default_and_shadow_preserve_off_runtime(self):
        for report in self.reports.values():
            self.assertEqual(Path(report["imported_runtime"]), ROOT / "v0948_next/gateway_integration.py")
            self.assertEqual(report["runtime_version"], CHILD_VERSION)
            self.assertEqual(list(report["scenarios"]), list(SCENARIOS))
        for name, original in self.reports["off"]["scenarios"].items():
            for mode in ("baseline", "shadow"):
                with self.subTest(scenario=name, mode=mode):
                    self.assertEqual(normalize_runtime(original),
                                     normalize_runtime(self.reports[mode]["scenarios"][name]))
        for mode in ("baseline", "off"):
            self.assertTrue(all(not rows for rows in self.reports[mode]["observations"].values()))

    def test_shadow_exposes_only_content_free_context_view_on_relevant_events(self):
        child = self.reports["shadow"]["observations"]
        self.assertEqual(list(child), list(SCENARIOS))
        for name in SCENARIOS:
            with self.subTest(scenario=name):
                self.assertTrue(child[name])
                consult = [e for e in child[name] if e["event_type"] == "actual_action"
                           and e["data"]["route"] == "proposal_review"]
                memo_ok = name != "proposal_memo_failed"
                for event in child[name]:
                    has_view = "context_view" in event["data"]
                    if event["event_type"] not in CONTEXT_VIEW_EVENTS:
                        self.assertFalse(has_view)
                    elif event["event_type"] == "actual_action":
                        self.assertEqual(has_view, memo_ok and event in consult)
                    else:
                        self.assertEqual(has_view, memo_ok and event["data"]["actor"] in ("D16", "D9"))
                for event in child[name]:
                    view = event["data"].get("context_view")
                    if view is None:
                        continue
                    if event["event_type"] == "actual_action":
                        self.assertEqual({k: view[k] for k in ("mode", "requested_mode", "assignment_source",
                                                                 "fallback", "shard_version", "delivered_to")},
                                         {"mode": "candidate_packet", "requested_mode": "candidate_packet",
                                          "assignment_source": "source_profile", "fallback": False,
                                          "shard_version": None,
                                          "delivered_to": sorted(a for a in event["data"]["dispatched_members"]
                                                                 if a in ("D16", "D9"))})
                        self.assertEqual(view["delivered_to"], ["D16", "D9"])
                        self.assertNotIn("actors", view)
                    else:
                        self.assertEqual(set(view), {"raw_ref_count", "summarized_ref_count", "omitted_ref_count",
                                                     "truncated_ref_count", "packet_chars", "shard_count",
                                                     "shard_versions"})
                    text = json.dumps(view)
                    for private in ("history-", "parallel-", "tool:", "inspect", "setting", "observed", MEMO):
                        self.assertNotIn(private, text)

    def test_observation_normalizer_hides_only_ids_clocks_offsets_and_context_view(self):
        events = deepcopy(self.reports["shadow"]["observations"]["proposal_all"])
        baseline = normalize_observations(events)
        self.assertEqual(normalize_observations(events), baseline, "deterministic")
        self.assertIn("context_view", next(e for e in events if e["event_type"] == "actual_action")["data"])
        mutated = deepcopy(events)
        next(e for e in mutated if e["event_type"] == "expert_completion")["data"]["candidate_status"] = "error"
        self.assertNotEqual(normalize_observations(mutated), baseline)
        mutated = deepcopy(events)
        next(e for e in mutated if e["event_type"] == "decision_state")["data"]["context_view"] = {"mode": "x"}
        self.assertNotEqual(normalize_observations(mutated), baseline)
        mutated = deepcopy(events)
        # Renaming keeps id relations: splitting one request into two ids is visible.
        mutated[-1]["request_id"] = str(UUID(int=99))
        self.assertNotEqual(normalize_observations(mutated), baseline)

    def test_usage_accounts_for_every_returned_memo_review_compact_and_retry(self):
        for name, report in self.reports["shadow"]["scenarios"].items():
            groups = event_groups(self.reports["shadow"]["observations"][name])
            calls = [call for group in groups for call in data_for(group, "resource_cost")["model_calls"]]
            with self.subTest(scenario=name):
                self.assertEqual(len(calls), len(report["requests"]))
                self.assertEqual([call["actor"] for call in calls],
                                 [request["body"]["model"] for request in report["requests"]])
                self.assertEqual([call["purpose"] for call in calls],
                                 [request["phase"] for request in report["requests"]])
                returned = [call for call in calls if call["http_status"] == 200]
                self.assertEqual(sum(data_for(group, "resource_cost")["reported_completion_tokens"] or 0
                                     for group in groups), len(returned) * 12)
                for call in calls:
                    self.assertEqual(call["usage"], {"prompt_tokens": 120, "completion_tokens": 12,
                                                    "total_tokens": 132} if call["http_status"] == 200
                                     else {"prompt_tokens": None, "completion_tokens": None,
                                           "total_tokens": None})

    def test_events_validate_are_ordered_and_never_claim_expert_adoption(self):
        for name, events in self.reports["shadow"]["observations"].items():
            for group in event_groups(events):
                with self.subTest(scenario=name, request=group[0]["request_id"]):
                    kinds = [event["event_type"] for event in group]
                    self.assertEqual(kinds[:3], ["decision_state", "shadow_action", "actual_action"])
                    self.assertEqual(kinds[-3:], ["executor_action", "resource_cost", "request_end"])
                    self.assertEqual([event["sequence"] for event in group], list(range(1, len(group) + 1)))
                    self.assertEqual(len({event["decision_id"] for event in group}), 1)
                    self.assertEqual(len({event["event_id"] for event in group}), len(group))
                    DecisionState.model_validate(data_for(group, "decision_state")["features"])
                    shadow = data_for(group, "shadow_action")
                    Action.model_validate(shadow["action"])
                    self.assertFalse(shadow["executed"])
                    self.assertFalse(shadow["action"]["trained"])
                    actual = data_for(group, "actual_action")
                    self.assertIsNone(actual["assignment_probability"])
                    self.assertIsNone(actual["delivered"], "preexecutor event cannot know later delivery")
                    Action.model_validate(actual["selected_action"])
                    self.assertEqual(data_for(group, "executor_action")["advice_in_request"],
                                     any(call["advice_in_request"]
                                         for call in data_for(group, "resource_cost")["model_calls"]))
                    for event in group:
                        if event["event_type"] == "expert_completion":
                            self.assertIsNone(event["data"]["adopted"])
                            self.assertIsNone(event["data"]["new_information"])


class CollectiveRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.network_guard = patch("socket.socket.connect", side_effect=AssertionError("network prohibited"))
        self.network_guard.start()
        self.addCleanup(self.network_guard.stop)

    async def test_shadow_never_changes_initial_always_auto_panel_once_or_disabled_routes(self):
        for request_mode, disabled in (("initial_panel", False), ("always", False), ("auto", False),
                                       ("panel_once", False), ("always", True)):
            transcripts = {}
            for observer_mode in ("off", "shadow"):
                with self.subTest(request_mode=request_mode, disabled=disabled, observer_mode=observer_mode):
                    async with runtime_case(observer_mode) as case:
                        # The inherited panel_once gate uses this request nonce in its trace.
                        with patch("v0948_next.gateway_integration.uuid.uuid4", return_value=UUID(int=88)):
                            results = [await case.complete(body_for(request_mode, disabled=disabled))
                                       for _ in range(2)]
                        transcripts[observer_mode] = normalize_runtime({
                            "requests": case.requests, "results": results,
                            "events": case.stream_events, "metrics": case.orchestrator.metrics()})
                        if observer_mode == "shadow":
                            groups = event_groups(case.events())
                            self.assertEqual(len(groups), 2)
                            decisions = [data_for(group, "decision_state")["features"] for group in groups]
                            self.assertEqual([row["prior_completed_requests"] for row in decisions], [0, 1])
                            actual = [data_for(group, "actual_action") for group in groups]
                            expected = 0 if disabled or request_mode == "auto" else 3
                            self.assertEqual(len(actual[0]["dispatched_members"]), expected)
                            self.assertEqual(len(actual[1]["dispatched_members"]),
                                             0 if request_mode == "initial_panel" else expected)
                            self.assertEqual(data_for(groups[0], "executor_action")["advice_in_request"],
                                             bool(expected))
            self.assertEqual(transcripts["off"], transcripts["shadow"])

    async def test_shadow_does_not_reenable_disabled_reviewers(self):
        async with runtime_case(disabled_actors=("D9", "D13")) as case:
            await case.complete(body_for("initial_panel"))
            events = case.events()
            self.assertEqual([request["body"]["model"] for request in case.requests], ["D12", "D16", "D12"])
            self.assertEqual(data_for(events, "actual_action")["dispatched_members"], ["D16"])
            self.assertEqual(data_for(events, "actual_action")["requested_members"], ["D16"])
            self.assertNotIn("D9", data_for(events, "shadow_action")["action"]["members"])
            self.assertNotIn("D13", data_for(events, "shadow_action")["action"]["members"])

    async def test_memo_only_consult_claims_no_delivered_context_view(self):
        """No D16/D9 call dispatched (the no_candidate arm): the view is not claimed as delivered."""
        for request_mode in ("always", "initial_panel"):
            with self.subTest(request_mode=request_mode):
                async with runtime_case(disabled_actors=("D16", "D9")) as case:
                    await case.complete(body_for(request_mode))
                    events = case.events()
                    self.assertEqual([request["body"]["model"] for request in case.requests], ["D12", "D13", "D12"])
                    actual = data_for(events, "actual_action")
                    self.assertEqual(actual["dispatched_members"], ["D13"])
                    view = actual["context_view"]
                    self.assertIsNone(view["mode"])
                    self.assertEqual(view["delivered_to"], [])
                    self.assertEqual(view["requested_mode"], "candidate_packet")
                    self.assertEqual(set(view), {"mode", "requested_mode", "view_version", "shard_version",
                                                 "assignment_source", "fallback", "ledger_tool_exchanges",
                                                 "ledger_error_signal_exchanges", "delivered_to"})
                    completions = [e["data"] for e in events if e["event_type"] == "expert_completion"]
                    self.assertEqual([c["actor"] for c in completions], ["D13"])
                    self.assertNotIn("context_view", completions[0])
                    text = json.dumps(view)
                    for private in ("history-", "tool:", "user:", "setting", "inspect", MEMO, CANARY):
                        self.assertNotIn(private, text)
        # One candidate expert dispatched: only that one is a recipient.
        async with runtime_case(disabled_actors=("D9",)) as case:
            await case.complete(body_for("always"))
            view = data_for(case.events(), "actual_action")["context_view"]
            self.assertEqual((view["mode"], view["delivered_to"]), ("candidate_packet", ["D16"]))

    async def test_scope_requires_valid_explicit_run_trial_attempt_and_task_identity(self):
        invalid = [None, {}, {**SCOPE, "attempt_id": "not-a-uuid"},
                   {key: value for key, value in SCOPE.items() if key != "trial_id"}]
        bodies = [body_for(scope=scope) for scope in invalid]
        for field in (None, "task_name"):
            body = body_for()
            body["metadata"].pop("task_id")
            if field:
                body["metadata"][field] = "same-stable-task"
            bodies.append(body)
        async with runtime_case() as case:
            for body in bodies:
                await case.complete(body)
                await case.complete(body)
            groups = event_groups(case.events())
            self.assertEqual(len(groups), 2 * len(bodies))
            for group in groups:
                self.assertEqual(group[0]["scope_kind"], "request_only")
                self.assertEqual(data_for(group, "decision_state")["features"]["prior_completed_requests"], 0)
                self.assertEqual(data_for(group, "decision_state")["features"]["history_scope"],
                                 "request_only_no_linkage")
            self.assertEqual(len({group[0]["attempt_id"] for group in groups}), len(groups))
            self.assertEqual(case.orchestrator.coordination_observer.histories, {})

    async def test_same_task_different_attempt_run_and_trial_never_share_history(self):
        scopes = [SCOPE, {**SCOPE, "attempt_id": OTHER_ATTEMPT},
                  {**SCOPE, "run_id": OTHER_ATTEMPT}, {**SCOPE, "trial_id": OTHER_ATTEMPT}, SCOPE]
        async with runtime_case() as case:
            for scope in scopes:
                await case.complete(body_for(scope=scope))
            groups = event_groups(case.events())
            features = [data_for(group, "decision_state")["features"] for group in groups]
            self.assertEqual([row["prior_completed_requests"] for row in features], [0, 0, 0, 0, 1])
            self.assertEqual([row["prior_reported_completion_tokens"] for row in features],
                             [None, None, None, None, 12])
            self.assertNotEqual(groups[0][0]["task_id"], groups[1][0]["task_id"])
            self.assertEqual(groups[0][0]["task_id"], groups[-1][0]["task_id"])

    async def test_instance_id_can_link_only_completed_requests(self):
        body = body_for()
        body["metadata"]["instance_id"] = body["metadata"].pop("task_id")
        async with runtime_case() as case:
            await case.complete(body)
            await case.complete(body)
            groups = event_groups(case.events())
            self.assertTrue(all(group[0]["scope_kind"] == "attempt" for group in groups))
            self.assertEqual(data_for(groups[1], "decision_state")["features"]["prior_completed_requests"], 1)

    async def test_concurrent_requests_are_isolated_and_only_completed_prior_state_is_visible(self):
        started, release = asyncio.Event(), asyncio.Event()
        count = 0

        async def handler(case, request, body, phase):
            nonlocal count
            count += 1
            if count <= 2:
                if count == 2:
                    started.set()
                await release.wait()

        async with runtime_case(handler=handler) as case:
            tasks = [asyncio.create_task(case.complete(body_for())) for _ in range(2)]
            await asyncio.wait_for(started.wait(), timeout=2)
            self.assertFalse(case.log_path.exists(), "events must be buffered until request end")
            release.set()
            await asyncio.gather(*tasks)
            await case.complete(body_for())
            groups = event_groups(case.events())
            self.assertEqual(len(groups), 3)
            self.assertEqual([data_for(group, "decision_state")["features"]["prior_completed_requests"]
                              for group in groups], [0, 0, 2])
            self.assertEqual([data_for(group, "resource_cost")["model_call_count"] for group in groups], [1, 1, 1])
            self.assertEqual(len({group[0]["decision_id"] for group in groups}), 3)
            self.assertIsNone(observer.CURRENT.get())
            self.assertIsNone(observer.CURRENT_CALL.get())

    async def test_private_contents_arguments_tools_urls_and_outcomes_never_enter_new_jsonl(self):
        body = body_for("initial_panel", task_id=CANARY)
        body["messages"][2]["content"] = CANARY + " user https://private.invalid/" + CANARY
        body["messages"][3]["tool_calls"][0]["function"] = {"name": CANARY, "arguments": CANARY}
        body["messages"][4]["content"] = CANARY + " tool result"
        body["tools"][0]["function"]["description"] = CANARY
        body["metadata"].update(outcome=CANARY, reward=999, future_status=CANARY)
        body["chat_template_kwargs"]["private_hint"] = CANARY
        seen_features = []
        preexecutor_events = []

        async def handler(case, request, upstream, phase):
            current = observer.CURRENT.get()
            seen_features.append(deepcopy(data_for(current.events, "decision_state")["features"]))
            self.assertFalse(case.log_path.exists())
            if phase == "executor":
                preexecutor_events.extend(deepcopy(current.events))
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": CANARY, "type": "function", "function": {"name": CANARY, "arguments": CANARY}}]}
                return httpx.Response(200, json=envelope("D12", finish="tool_calls", message=message))

        async with runtime_case(handler=handler) as case:
            await case.complete(body)
            raw = case.log_path.read_text()
            self.assertNotIn(CANARY, raw)
            self.assertNotIn("https://", raw)
            events = case.events()
            self.assertEqual(events[:len(preexecutor_events)], preexecutor_events)
            features = data_for(events, "decision_state")["features"]
            self.assertTrue(all(snapshot == features for snapshot in seen_features))
            for forbidden in ("reward", "outcome", "future_status", "candidate_status", "finish_reason",
                              "adopted", "task_success", "current_response", "model_calls"):
                self.assertNotIn(forbidden, features)
            self.assertEqual(features["prior_expert_completions"], {})
            self.assertIsNone(features["prior_reported_completion_tokens"])
            self.assertFalse(data_for(events, "executor_action")["task_success_inferred"])
            self.assertEqual(len(data_for(events, "executor_action")["tool_name_refs"]), 1)

    async def test_unknown_or_invalid_usage_stays_null_not_zero(self):
        for usage in (None, {}, {"prompt_tokens": -1, "completion_tokens": True, "total_tokens": "132"}):
            async def handler(case, request, body, phase):
                payload = envelope(body["model"])
                payload["usage"] = usage
                return httpx.Response(200, json=payload)

            with self.subTest(usage=usage):
                async with runtime_case(handler=handler) as case:
                    await case.complete(body_for())
                    cost = data_for(case.events(), "resource_cost")
                    self.assertEqual(cost["calls_missing_usage"], 1)
                    for key in ("reported_prompt_tokens", "reported_completion_tokens", "reported_total_tokens",
                                "gpu_seconds", "monetary_cost"):
                        self.assertIsNone(cost[key])
                    self.assertEqual(cost["model_calls"][0]["usage"],
                                     {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None})

    async def test_observer_callback_and_disk_failures_are_fail_open(self):
        async with runtime_case("off") as baseline:
            expected = await baseline.complete(body_for("initial_panel"))
            requests = deepcopy(baseline.requests)
        for method in ("decision", "actual_action", "begin_call", "end_call", "final_executor", "close"):
            with self.subTest(callback=method):
                async with runtime_case() as case:
                    with patch.object(observer.RequestObservation, method, side_effect=RuntimeError("fixture failure")):
                        result = await case.complete(body_for("initial_panel"))
                    self.assertEqual(normalize_runtime(result), normalize_runtime(expected))
                    self.assertEqual(case.requests, requests)
                    self.assertGreater(case.orchestrator.coordination_observer.errors, 0)
                    self.assertIsNone(observer.CURRENT.get())
        async with runtime_case() as case:
            with patch.object(case.orchestrator.coordination_observer, "begin", side_effect=RuntimeError("fixture failure")):
                result = await case.complete(body_for("initial_panel"))
            self.assertEqual(normalize_runtime(result), normalize_runtime(expected))
            self.assertEqual(case.requests, requests)
            self.assertEqual(case.orchestrator.coordination_observer.errors, 1)
        async with runtime_case(log_directory=True) as case:
            result = await case.complete(body_for("initial_panel"))
            self.assertEqual(normalize_runtime(result), normalize_runtime(expected))
            self.assertEqual(case.requests, requests)
            self.assertEqual(case.orchestrator.coordination_observer.errors, 1)

    async def test_flush_occurs_once_only_after_all_models_and_closed_collector(self):
        async with runtime_case() as case:
            owner = case.orchestrator.coordination_observer
            original = owner.flush
            flushed = []

            def flush(events):
                self.assertTrue(observer.CURRENT.get().closed)
                self.assertEqual(case.requests[-1]["phase"], "executor")
                self.assertEqual(events[-1]["event_type"], "request_end")
                flushed.append(deepcopy(events))
                original(events)

            with patch.object(owner, "flush", side_effect=flush):
                await case.complete(body_for("initial_panel"))
            self.assertEqual(len(flushed), 1)
            self.assertEqual(case.events(), flushed[0])

    async def test_cancellation_propagates_and_closes_request_without_executor_success(self):
        started = asyncio.Event()
        captured = []

        async def handler(case, request, body, phase):
            captured.append(observer.CURRENT.get())
            started.set()
            await asyncio.Event().wait()

        async with runtime_case(handler=handler) as case:
            task = asyncio.create_task(case.complete(body_for()))
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            events = case.events()
            self.assertEqual(data_for(events, "request_end")["status"], "cancelled")
            self.assertNotIn("executor_action", [event["event_type"] for event in events])
            self.assertEqual(data_for(events, "resource_cost")["model_calls"][0]["status"], "cancelled")
            before = deepcopy(captured[0].events)
            captured[0].emit("executor_action", {"bad": True})
            captured[0].close("returned")
            self.assertEqual(captured[0].events, before)
            self.assertEqual(case.events(), events)
            self.assertIsNone(observer.CURRENT.get())

    async def test_late_cancellation_resistant_review_cannot_mutate_closed_events_or_costs(self):
        release, cancelled = asyncio.Event(), asyncio.Event()
        contexts, late_tasks = [], []

        async def handler(case, request, body, phase):
            if body["model"] == "D9":
                contexts.append(observer.CURRENT.get())
                late_tasks.append(asyncio.current_task())
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    await release.wait()

        async with runtime_case(handler=handler, deadline=0.1) as case:
            result = await asyncio.wait_for(case.complete(body_for("initial_panel")), timeout=2)
            await asyncio.wait_for(cancelled.wait(), timeout=2)
            self.assertEqual(result["status_code"], 200)
            before = deepcopy(contexts[0].events)
            recorded = case.log_path.read_bytes()
            cost = data_for(before, "resource_cost")
            late = next(call for call in cost["model_calls"] if call["actor"] == "D9")
            self.assertIsNone(late["usage"]["total_tokens"])
            release.set()
            await asyncio.wait_for(late_tasks[0], timeout=2)
            self.assertEqual(contexts[0].events, before)
            self.assertEqual(case.log_path.read_bytes(), recorded)

    async def test_stream_usage_merges_returned_chunks_without_requesting_extra_usage(self):
        async def handler(case, request, body, phase):
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Done"},
                              "finish_reason": None}], "usage": {"prompt_tokens": 31}},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "usage": {"completion_tokens": 13, "total_tokens": 44}},
            ]
            content = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, content=content, headers={"content-type": "text/event-stream"})

        transcripts = {}
        for mode in ("off", "shadow"):
            async with runtime_case(mode, handler=handler) as case:
                real_client = httpx.AsyncClient
                with patch("v0948_next.gateway_base.httpx.AsyncClient",
                           side_effect=lambda **kwargs: real_client(transport=httpx.MockTransport(case.upstream), **kwargs)):
                    body = body_for()
                    body["stream"] = True
                    result = await case.complete(body)
                self.assertNotIn("stream_options", case.requests[0]["body"])
                self.assertEqual(result["payload"]["choices"][0]["message"]["content"], "Done")
                transcripts[mode] = {"requests": case.requests, "result": result, "events": case.stream_events}
                if mode == "shadow":
                    cost = data_for(case.events(), "resource_cost")
                    self.assertEqual(cost["model_call_count"], 1)
                    self.assertEqual(cost["model_calls"][0]["usage"],
                                     {"prompt_tokens": 31, "completion_tokens": 13, "total_tokens": 44})
                    self.assertEqual(cost["calls_missing_usage"], 0)
        self.assertEqual(normalize_runtime(transcripts["off"]), normalize_runtime(transcripts["shadow"]))

    async def test_on_mode_is_rejected_before_any_model_call(self):
        with self.assertRaisesRegex(ValueError, "off or shadow"):
            async with runtime_case("on"):
                self.fail("unvalidated active policy was accepted")


if __name__ == "__main__":
    unittest.main()
