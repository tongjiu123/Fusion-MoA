"""Gateway-level checks of the v0.10.1.1 expert context views.

    .venv/bin/python -m unittest discover -s tests -p test_expert_context_gateway.py -v

The real ``GenericMOAOrchestrator`` runs one always-mode consult over a scripted
Claude Code style conversation; every upstream model call goes through
``httpx.MockTransport`` and sockets are denied. The views may change only the
user packet of the read-only D16/D9 candidate experts. Their system prompts, the
Memo, D13 and every D12 executor request must stay byte-identical across views,
the default trace/observer JSONL must stay content- and identifier-free, and the
private expert-io capture must reproduce what each expert was actually sent.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from collective_context import DEFAULT_VIEW_MODE, VIEW_MODES, build_expert_views
from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint
from v0948_next.proposal_review import (
    INDEPENDENT_INSTRUCTION, INDEPENDENT_ROLES, REVIEW_INSTRUCTION, REVIEW_ROLES,
    independent_packet, review_guidance, review_packet,
)
from v0948_next.task_identity import resolve_task_identity


ACTORS = ("D16", "D9", "D13")
CANDIDATES = ("D16", "D9")
TASK_ID = "expert-context-gateway-fixture"
MEMO = ("NEXT ACTION: report the passing suite. VERIFIED STATE: add() now returns a + b. "
        "UNRESOLVED: none.")
OUTPUTS = {
    "D16": "CHANGE: keep the one-line fix. BASIS: suite passed. NEXT STEP: report the diff.",
    "D9": "ROUTE: confirm no test file changed. BASIS: constraint. NEXT STEP: git status.",
    "D13": "STATE_OK",
}
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.0, "repetition_penalty": 1.0,
            "chat_template_kwargs": {"enable_thinking": True}}
TOOLS = [
    {"type": "function", "function": {"name": "Bash", "description": "Run a shell command.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                    "required": ["command"]}}},
    {"type": "function", "function": {"name": "Read", "description": "Read a file.",
     "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"]}}},
    {"type": "function", "function": {"name": "Edit", "description": "Replace text in a file.",
     "parameters": {"type": "object", "properties": {
         "file_path": {"type": "string"}, "old_string": {"type": "string"},
         "new_string": {"type": "string"}}, "required": ["file_path", "old_string", "new_string"]}}},
]


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


# Harness system prompt, user task, tool rounds with an error result, a mid-task user
# constraint and a final parallel 2-call batch; the request ends on returned results.
HISTORY = [
    {"role": "system", "content": "You are an interactive CLI coding agent. Use the provided tools; "
                                  "the user's latest constraints take precedence."},
    {"role": "user", "content": "tests/test_calc.py::test_add fails. Fix /app/src/calc.py so the suite passes."},
    {"role": "assistant", "content": "I'll look at the repository layout first.",
     "tool_calls": [call("toolu_PRIV_ls_01", "Bash", {"command": "ls -R /app"})]},
    result("toolu_PRIV_ls_01", "/app:\nsrc\ntests\n\n/app/src:\ncalc.py\n\n/app/tests:\ntest_calc.py"),
    {"role": "assistant", "content": None,
     "tool_calls": [call("toolu_PRIV_read_02", "Read", {"file_path": "/app/src/calc.py"})]},
    result("toolu_PRIV_read_02", "def add(a, b):\n    return a - b  # PRIVATE_SOURCE_LINE\n"),
    {"role": "assistant", "content": None,
     "tool_calls": [call("toolu_PRIV_test_03", "Bash", {"command": "cd /app && python -m pytest -q"})]},
    result("toolu_PRIV_test_03", "Exit code 1\nF\nFAILED tests/test_calc.py::test_add - "
                                 "AssertionError: assert -1 == 3\n1 failed in 0.02s"),
    {"role": "user", "content": "Constraint: do not modify anything under /app/tests."},
    {"role": "assistant", "content": "Fixing the operator in calc.py only.",
     "tool_calls": [call("toolu_PRIV_edit_04", "Edit", {"file_path": "/app/src/calc.py",
                                                         "old_string": "return a - b",
                                                         "new_string": "return a + b"})]},
    result("toolu_PRIV_edit_04", "The file /app/src/calc.py has been updated successfully."),
    {"role": "assistant", "content": "Running the suite and checking the diff in parallel.",
     "tool_calls": [call("toolu_PRIV_test_05", "Bash", {"command": "cd /app && python -m pytest -q"}),
                    call("toolu_PRIV_diff_06", "Bash", {"command": "cd /app && git diff --stat"})]},
    result("toolu_PRIV_test_05", ".\n1 passed in 0.01s"),
    result("toolu_PRIV_diff_06", " src/calc.py | 2 +-\n 1 file changed, 1 insertion(+), 1 deletion(-)"),
]
NEXT_CALL = call("toolu_PRIV_next_07", "Bash", {"command": "cd /app && git status --short"})
CALL_IDS = [c["id"] for m in HISTORY for c in m.get("tool_calls") or []] + [NEXT_CALL["id"]]
PRIVATE_FRAGMENTS = (
    *CALL_IDS, "toolu_", "/app", "calc.py", "test_calc", "PRIVATE_SOURCE_LINE", "AssertionError",
    "1 passed", "file changed", "git diff", "pytest", "do not modify", "Fix /app", "harness",
    "interactive CLI", MEMO, *OUTPUTS.values(), "tool:", "user:",
)


def text_content(message):
    content = message.get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


def compact(value):
    """The exact serialization collect_candidates uses for an expert user message."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def profiles(view=None, *, capture=True, budgets=None):
    data = {
        "proposal": {"max_tokens": 192, "temperature": 0.37},
        "reviewers": {actor: {"max_tokens": 96 + index, "timeout_seconds": 5,
                              "temperature": 0.11 + index / 10}
                      for index, actor in enumerate(ACTORS)},
    }
    if view is not None or budgets is not None:
        data["candidate_context"] = {key: value for key, value in
                                     (("view", view), ("budgets", budgets)) if value is not None}
    if capture:
        data["research_capture"] = {"expert_io": True}
    return data


def request_body(messages=HISTORY):
    return {"model": "fusion-moa-v01011-general", "messages": deepcopy(messages),
            "metadata": {"task_id": TASK_ID, "moa": {"mode": "always"}},
            "tools": deepcopy(TOOLS), "tool_choice": "auto", "parallel_tool_calls": True,
            "max_tokens": 4000, "reasoning_effort": "high", "stream": False, **deepcopy(SAMPLING)}


def envelope(model, message, finish):
    return {"id": "chatcmpl-offline-fixture", "object": "chat.completion", "created": 1700000000,
            "model": model, "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132}}


class ExpertContextGatewayTests(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    async def asyncSetUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network prohibited"))
        guard.start()
        self.addCleanup(guard.stop)

    async def run_consults(self, profile, *, consults=1, before_consult=None, after_consult=None,
                           coordination_mode="shadow", prepare=None):
        """Run ``consults`` always-mode requests on one orchestrator and collect every artifact."""
        with tempfile.TemporaryDirectory(prefix="fusion-expert-context-") as temporary:
            directory = Path(temporary)
            requests = []

            async def upstream(request):
                body = json.loads(request.content)
                system = text_content(body["messages"][0])
                phase = ("memo" if "[MOA internal Current Action Memo" in system else
                         "review" if body["model"] in ACTORS else "executor")
                requests.append(SimpleNamespace(phase=phase, actor=body["model"], body=body,
                                                raw=bytes(request.content)))
                if phase == "memo":
                    message, finish = {"role": "assistant", "content": MEMO}, "stop"
                elif phase == "review":
                    message, finish = {"role": "assistant", "content": OUTPUTS[body["model"]]}, "stop"
                else:
                    message = {"role": "assistant", "content": None, "tool_calls": [deepcopy(NEXT_CALL)]}
                    finish = "tool_calls"
                return httpx.Response(200, json=envelope(body["model"], message, finish))

            async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
                orchestrator = GenericMOAOrchestrator(
                    executor=ModelEndpoint("D12", "https://offline.invalid/D12/v1"),
                    analysts={actor: ModelEndpoint(actor, f"https://offline.invalid/{actor}/v1")
                              for actor in ACTORS},
                    run_id="expert-context-gateway", trace_path=directory / "trace.jsonl", client=client,
                    analyst_deadline_seconds=5, analyst_max_tokens=144, executor_timeout_seconds=9,
                    executor_max_tokens=2048, output_recovery_max_tokens=128,
                    panel_strategy="proposal_review", proposal_review_profiles=profile,
                    coordination_mode=coordination_mode,
                )
                if prepare is not None:
                    prepare(orchestrator, directory)
                results = []
                try:
                    for index in range(consults):
                        if before_consult is not None:
                            before_consult(orchestrator, index)
                        body = request_body()
                        identity = resolve_task_identity(body["messages"], body["metadata"])
                        results.append(await orchestrator.complete(
                            body, identity=identity, public_model=body["model"], managed=True))
                        if after_consult is not None:
                            after_consult(orchestrator, index)
                finally:
                    await orchestrator.aclose()

            def read(name):
                path = directory / name
                return path.read_text(encoding="utf-8") if path.is_file() else None

            capture_path = directory / "expert-io.jsonl"
            return SimpleNamespace(
                requests=requests, results=results, orchestrator=orchestrator,
                identity=identity, expert_io_path=orchestrator.expert_io_path,
                trace_raw=read("trace.jsonl"), observer_raw=read("trace.collective.jsonl"),
                expert_io_raw=read("expert-io.jsonl"),
                expert_io_mode=(stat.S_IMODE(capture_path.stat().st_mode)
                                if capture_path.is_file() else None),
            )

    @staticmethod
    def by_phase(run, phase, actor=None, consult=0):
        """Requests of one phase (and actor) belonging to the ``consult``-th request."""
        selected, seen = [], -1
        for request in run.requests:
            if request.phase == "memo":
                seen += 1
            if seen == consult and request.phase == phase and (actor is None or request.actor == actor):
                selected.append(request)
        return selected

    def one(self, run, phase, actor=None, consult=0):
        selected = self.by_phase(run, phase, actor, consult)
        self.assertEqual(len(selected), 1, (phase, actor, consult))
        return selected[0]

    @staticmethod
    def traces(run):
        return [json.loads(line) for line in run.trace_raw.splitlines()]

    @staticmethod
    def observations(run):
        return [json.loads(line) for line in (run.observer_raw or "").splitlines()]

    @staticmethod
    def captures(run):
        return [json.loads(line) for line in (run.expert_io_raw or "").splitlines()]

    @staticmethod
    def expected_views(mode, budgets=None):
        messages = deepcopy(HISTORY)
        return build_expert_views(mode, messages, messages, budgets=budgets,
                                  baseline_packet=independent_packet)

    async def run_all_modes(self):
        return {mode: await self.run_consults(profiles(mode)) for mode in VIEW_MODES}

    async def test_candidate_system_prompts_are_mode_invariant_and_packets_equal_views(self):
        runs = await self.run_all_modes()
        self.assertEqual(VIEW_MODES, ("candidate_packet", "full_history", "static_shards"))
        packets = {}
        for actor in CANDIDATES:
            expected_system = INDEPENDENT_INSTRUCTION + INDEPENDENT_ROLES[actor][1]
            systems, envelopes = set(), []
            for mode, run in runs.items():
                with self.subTest(actor=actor, mode=mode):
                    request = self.one(run, "review", actor)
                    messages = request.body["messages"]
                    self.assertEqual([m["role"] for m in messages], ["system", "user"])
                    systems.add(messages[0]["content"])
                    self.assertEqual(messages[0]["content"], expected_system)
                    view = self.expected_views(mode).context_by_actor[actor]
                    self.assertEqual(messages[1]["content"], compact(view))
                    self.assertEqual(json.loads(messages[1]["content"]), view)
                    self.assertNotIn("tools", request.body)
                    self.assertNotIn(MEMO, messages[1]["content"])
                    self.assertNotIn("Running the suite and checking the diff", messages[1]["content"])
                    packets[(actor, mode)] = view
                    # Everything except the user packet is identical across views.
                    envelopes.append({**request.body, "messages": [messages[0]]})
            self.assertEqual(len(systems), 1)
            self.assertTrue(all(item == envelopes[0] for item in envelopes))
        for actor in CANDIDATES:
            # Each non-default view really changes the packet and keeps the full latest batch.
            baseline = packets[(actor, "candidate_packet")]
            self.assertNotEqual(packets[(actor, "full_history")], baseline)
            self.assertNotEqual(packets[(actor, "static_shards")], baseline)
            for mode in VIEW_MODES:
                self.assertEqual(packets[(actor, mode)]["recent_completed_tool_exchanges"],
                                 baseline["recent_completed_tool_exchanges"])
                self.assertEqual(packets[(actor, mode)]["user_requirements"], baseline["user_requirements"])
            full = packets[(actor, "full_history")]
            self.assertEqual([e["evidence_ref"] for e in full["completed_tool_exchanges"]],
                             ["tool:toolu_PRIV_ls_01", "tool:toolu_PRIV_read_02",
                              "tool:toolu_PRIV_test_03", "tool:toolu_PRIV_edit_04"])
            self.assertIn("FAILED tests/test_calc.py::test_add", json.dumps(full))
            self.assertIn("context_shards", packets[(actor, "static_shards")])
        self.assertEqual([s["shard_id"] for s in packets[("D16", "static_shards")]["context_shards"]],
                         ["task-local-implementation", "task-local-state_constraint"])
        self.assertEqual([s["shard_id"] for s in packets[("D9", "static_shards")]["context_shards"]],
                         ["task-local-exploration", "task-local-state_constraint"])
        for mode, run in runs.items():
            with self.subTest(actor="D13", mode=mode):
                d13 = self.one(run, "review", "D13").body["messages"]
                self.assertEqual(d13[0]["content"], REVIEW_INSTRUCTION + REVIEW_ROLES["D13"][1])
                messages = deepcopy(HISTORY)
                self.assertEqual(d13[1]["content"], compact(review_packet(messages, messages, MEMO)))
                context = self.traces(run)[0]["collective"]["expert_context"]
                self.assertEqual(context["mode"], mode)
                self.assertEqual(context["requested_mode"], mode)
                self.assertEqual(context["assignment_source"], "source_profile")
                self.assertIsNone(context["fallback_error"])
                self.assertEqual(context, {**self.expected_views(mode).public_summary(), "fallback_error": None,
                                           "requested_mode": mode, "assignment_source": "source_profile"})

    async def test_memo_d13_and_executor_request_bytes_are_identical_across_modes(self):
        runs = await self.run_all_modes()
        reference = runs[DEFAULT_VIEW_MODE]
        for mode, run in runs.items():
            with self.subTest(mode=mode):
                self.assertEqual([(r.phase, r.actor) for r in run.requests][0], ("memo", "D12"))
                self.assertEqual(sorted((r.phase, r.actor) for r in run.requests),
                                 sorted([("memo", "D12"), ("review", "D16"), ("review", "D9"),
                                         ("review", "D13"), ("executor", "D12")]))
                self.assertEqual(self.one(run, "memo").raw, self.one(reference, "memo").raw)
                self.assertEqual(self.one(run, "review", "D13").raw, self.one(reference, "review", "D13").raw)
                self.assertEqual([r.raw for r in self.by_phase(run, "executor")],
                                 [r.raw for r in self.by_phase(reference, "executor")])
                self.assertEqual(run.results[0].payload, reference.results[0].payload)
                self.assertEqual(run.results[0].status_code, 200)
        executor = self.one(reference, "executor").body
        self.assertEqual([m for m in executor["messages"] if m["role"] != "system"],
                         [m for m in HISTORY if m["role"] != "system"])
        system = text_content(executor["messages"][0])
        self.assertIn(HISTORY[0]["content"], system)
        self.assertIn(review_guidance(MEMO, [
            {"actor": actor, "role": INDEPENDENT_ROLES[actor][0], "content": OUTPUTS[actor], "status": "ok"}
            for actor in ACTORS]), system)
        self.assertEqual(executor["tools"], TOOLS)
        for key, value in SAMPLING.items():
            self.assertEqual(executor[key], value)
        self.assertEqual(executor["max_tokens"], 2048)
        memo = self.one(reference, "memo").body
        self.assertNotIn("tools", memo)
        self.assertEqual(json.loads(memo["messages"][1]["content"]),
                         {"execution_record": HISTORY, "available_tools_read_only": TOOLS})

    async def test_candidate_packet_mode_is_exact_v01001_independent_packet(self):
        explicit = await self.run_consults(profiles("candidate_packet"))
        default = await self.run_consults(profiles(None))
        messages = deepcopy(HISTORY)
        expected = independent_packet(messages, messages)
        self.assertEqual(expected["user_requirements"],
                         [{"request_index": 1, "message": HISTORY[1]},
                          {"request_index": 8, "message": HISTORY[8]}])
        self.assertEqual(expected["recent_completed_tool_exchanges"], [
            {"context_index": 12, "call": HISTORY[11]["tool_calls"][0], "result": HISTORY[12]},
            {"context_index": 13, "call": HISTORY[11]["tool_calls"][1], "result": HISTORY[13]}])
        for actor in CANDIDATES:
            self.assertEqual(self.one(explicit, "review", actor).body["messages"][1]["content"], compact(expected))
        # The default profile (no candidate_context) sends exactly the same bytes upstream.
        self.assertEqual(sorted((r.phase, r.actor, r.raw) for r in default.requests),
                         sorted((r.phase, r.actor, r.raw) for r in explicit.requests))
        self.assertEqual(default.orchestrator.candidate_context_view, DEFAULT_VIEW_MODE)
        self.assertEqual(self.traces(default)[0]["collective"]["expert_context"],
                         self.traces(explicit)[0]["collective"]["expert_context"])

    async def test_expert_io_record_reproduces_exact_requests_and_outputs(self):
        runs = await self.run_all_modes()
        for mode, run in runs.items():
            with self.subTest(mode=mode):
                records = self.captures(run)
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(run.expert_io_mode, 0o600)
                self.assertEqual(run.orchestrator.expert_io_capture_count, 1)
                self.assertEqual(run.orchestrator.expert_io_capture_errors, 0)
                self.assertEqual(record["schema_version"], "fusion.v01011.expert_io.v1")
                self.assertEqual(record["task_id"], run.identity.internal_task_id)
                self.assertEqual(record["consult_sequence"], 1)
                self.assertEqual(record["requested_mode"], "always")
                self.assertIsNone(record["annotation"])
                self.assertEqual(record["raw_message_count"], len(HISTORY))
                self.assertEqual(record["executor_message_count"], len(HISTORY))
                self.assertEqual(record["status"], "memo_only_ready")
                self.assertIsNone(record["error_type"])
                trace = self.traces(run)[0]["collective"]
                self.assertEqual(record["expert_context"], trace["expert_context"])
                self.assertEqual(record["view_private"], self.expected_views(mode).meta)
                self.assertEqual(record["memo"]["text"], MEMO)
                self.assertEqual({k: v for k, v in record["memo"].items() if k != "elapsed_seconds"},
                                 {"text": MEMO, "status_code": 200, "finish_reason": "stop",
                                  "usage": {"prompt_tokens": 120, "completion_tokens": 12, "total_tokens": 132},
                                  "content_chars": len(MEMO)})
                self.assertEqual([e["actor"] for e in record["experts"]], list(ACTORS))
                for expert in record["experts"]:
                    request = self.one(run, "review", expert["actor"])
                    self.assertEqual(expert["input_messages"], request.body["messages"])
                    self.assertEqual(expert["output"], OUTPUTS[expert["actor"]])
                    self.assertEqual(expert["model"], expert["actor"])
                    self.assertEqual(expert["status"], "ok")
                    self.assertEqual(expert["finish_reason"], "stop")
                    self.assertEqual(expert["request_count"], 1)
                    self.assertEqual(expert["usage"], {"prompt_tokens": 120, "completion_tokens": 12,
                                                       "total_tokens": 132})
                    self.assertNotIn("content", expert)
                    # Delivery fields for the preregistered per view x consult x expert table.
                    self.assertTrue(expert["dispatched"])
                    self.assertEqual(expert["packet_chars"], len(request.body["messages"][1]["content"]))
                    self.assertEqual(expert["received_context_view"], expert["actor"] in CANDIDATES)
                    self.assertTrue(expert["delivered_to_guidance"])
                self.assertEqual(record["context_view_delivered_to"], list(CANDIDATES))
                for actor in CANDIDATES:
                    self.assertEqual(next(e for e in record["experts"] if e["actor"] == actor)["packet_chars"],
                                     record["view_private"]["actors"][actor]["packet_chars"])
                self.assertIn(record["guidance"], text_content(self.one(run, "executor").body["messages"][0]))
        # Capture is off by default: no private file, no counters.
        plain = await self.run_consults(profiles(None, capture=False))
        self.assertIsNone(plain.expert_io_raw)
        self.assertFalse(plain.orchestrator.expert_io_capture)
        self.assertEqual(plain.orchestrator.expert_io_capture_count, 0)
        self.assertEqual(sorted((r.phase, r.actor, r.raw) for r in plain.requests),
                         sorted((r.phase, r.actor, r.raw) for r in runs[DEFAULT_VIEW_MODE].requests))

    async def test_default_trace_and_observer_logs_hold_no_ids_paths_or_content(self):
        runs = await self.run_all_modes()
        for mode, run in runs.items():
            with self.subTest(mode=mode):
                self.assertTrue(run.trace_raw and run.observer_raw)
                for name, raw in (("trace", run.trace_raw), ("observer", run.observer_raw)):
                    for fragment in PRIVATE_FRAGMENTS:
                        self.assertNotIn(fragment, raw, f"{name} leaked {fragment!r}")
                # The private capture does hold them, so the check above is not vacuous.
                for fragment in ("toolu_PRIV_test_05", "toolu_PRIV_diff_06", "/app/src/calc.py",
                                 "1 passed", MEMO, *OUTPUTS.values()):
                    self.assertIn(fragment, run.expert_io_raw)
                if mode == "full_history":
                    for fragment in (*CALL_IDS[:-1], "PRIVATE_SOURCE_LINE", "AssertionError"):
                        self.assertIn(fragment, run.expert_io_raw)
                events = self.observations(run)
                actual = next(e["data"] for e in events if e["event_type"] == "actual_action")
                self.assertEqual(actual["context_view"]["mode"], mode)
                self.assertEqual(actual["context_view"]["requested_mode"], mode)
                self.assertEqual(actual["context_view"]["assignment_source"], "source_profile")
                self.assertFalse(actual["context_view"]["fallback"])
                completions = {e["data"]["actor"]: e["data"] for e in events
                               if e["event_type"] == "expert_completion"}
                self.assertEqual(sorted(completions), sorted(ACTORS))
                self.assertNotIn("context_view", completions["D13"])
                summary = self.expected_views(mode).public_summary()["actors"]
                for actor in CANDIDATES:
                    view = completions[actor]["context_view"]
                    self.assertEqual(view["packet_chars"], summary[actor]["packet_chars"])
                    self.assertEqual(view["shard_count"], len(summary[actor]["shard_ids"]))

    async def test_unknown_view_or_invalid_research_profile_raises_at_construction(self):
        invalid = [
            {"candidate_context": {"view": "shards"}},
            {"candidate_context": {"view": "full_history", "extra": True}},
            {"candidate_context": "full_history"},
            {"candidate_context": {"budgets": {"full_history": {"max_chars": -1}}}},
            {"candidate_context": {"budgets": {"static_shards": {"unknown": 1}}}},
            {"candidate_context": {"budgets": {"static_shards": {"max_lines_per_shard": 0}}}},
            {"research_capture": {"expert_io": "yes"}},
            {"research_capture": {"expert_io": True, "raw": True}},
        ]
        requests = []

        async def upstream(request):
            requests.append(request)
            return httpx.Response(500)

        with tempfile.TemporaryDirectory(prefix="fusion-expert-context-") as temporary:
            async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
                for extra in invalid:
                    with self.subTest(profile=extra), self.assertRaises(ValueError):
                        GenericMOAOrchestrator(
                            executor=ModelEndpoint("D12", "https://offline.invalid/D12/v1"),
                            analysts={a: ModelEndpoint(a, f"https://offline.invalid/{a}/v1") for a in ACTORS},
                            run_id="invalid", trace_path=Path(temporary) / "trace.jsonl", client=client,
                            analyst_deadline_seconds=5, analyst_max_tokens=144, executor_timeout_seconds=9,
                            executor_max_tokens=2048, output_recovery_max_tokens=128,
                            panel_strategy="proposal_review",
                            proposal_review_profiles={**profiles(None, capture=False), **extra})
            self.assertEqual(requests, [])
            self.assertEqual(list(Path(temporary).iterdir()), [])

    async def test_context_view_override_applies_to_one_consult_then_profile_resumes(self):
        for source, override in (("candidate_packet", "static_shards"), ("full_history", "candidate_packet")):
            with self.subTest(source=source, override=override):
                def before(orchestrator, index):
                    if index == 0:  # what a private trial controller does for one consult
                        orchestrator._context_view_override = override
                        orchestrator._consult_annotation = {"trial_point": "target", "arm": override}

                def after(orchestrator, index):
                    orchestrator._context_view_override = None
                    orchestrator._consult_annotation = None

                run = await self.run_consults(profiles(source), consults=2,
                                              before_consult=before, after_consult=after)
                self.assertEqual(run.orchestrator.candidate_context_view, source)
                traces = [t["collective"]["expert_context"] for t in self.traces(run)]
                records = self.captures(run)
                for consult, (mode, assignment, annotation) in enumerate((
                        (override, "controller_point", {"trial_point": "target", "arm": override}),
                        (source, "source_profile", None))):
                    for actor in CANDIDATES:
                        self.assertEqual(self.one(run, "review", actor, consult).body["messages"][1]["content"],
                                         compact(self.expected_views(mode).context_by_actor[actor]))
                    self.assertEqual(traces[consult]["mode"], mode)
                    self.assertEqual(traces[consult]["requested_mode"], mode)
                    self.assertEqual(traces[consult]["assignment_source"], assignment)
                    self.assertEqual(records[consult]["annotation"], annotation)
                    self.assertEqual(records[consult]["consult_sequence"], consult + 1)
                    self.assertEqual(records[consult]["expert_context"], traces[consult])
                # Memo/D13/executor bytes are unaffected by the per-consult override.
                for phase, actor in (("memo", None), ("review", "D13"), ("executor", None)):
                    self.assertEqual(self.one(run, phase, actor, 0).raw, self.one(run, phase, actor, 1).raw)
                actions = [e["data"]["context_view"] for e in self.observations(run)
                           if e["event_type"] == "actual_action"]
                self.assertEqual([a["assignment_source"] for a in actions],
                                 ["controller_point", "source_profile"])

    async def test_view_budgets_from_the_profile_reach_the_builder(self):
        budgets = {"full_history": {"max_chars": 900, "max_result_chars": 40}}
        run = await self.run_consults(profiles("full_history", budgets=budgets))
        views = self.expected_views("full_history", budgets)
        for actor in CANDIDATES:
            packet = json.loads(self.one(run, "review", actor).body["messages"][1]["content"])
            self.assertEqual(packet, views.context_by_actor[actor])
            self.assertTrue(packet["omitted_exchange_refs"] or packet["truncated_exchange_refs"])
            self.assertNotEqual(packet, self.expected_views("full_history").context_by_actor[actor])
        self.assertEqual(self.captures(run)[0]["view_private"]["budgets"],
                         {"max_chars": 900, "max_result_chars": 40, "max_lines_per_shard": 0})

    async def test_view_builder_exception_falls_back_to_exact_v01001_packet_and_keeps_memo(self):
        reference = await self.run_consults(profiles("candidate_packet"))
        with patch("v0948_next.gateway_integration.build_expert_views",
                   side_effect=RuntimeError("PRIVATE_BUILDER_FAILURE_DETAIL")) as broken:
            run = await self.run_consults(profiles("static_shards"))
        self.assertEqual(broken.call_count, 1)
        messages = deepcopy(HISTORY)
        expected = compact(independent_packet(messages, messages))
        for actor in CANDIDATES:
            request = self.one(run, "review", actor)
            self.assertEqual(request.body["messages"][0]["content"],
                             INDEPENDENT_INSTRUCTION + INDEPENDENT_ROLES[actor][1])
            self.assertEqual(request.body["messages"][1]["content"], expected)
        # Every upstream request equals the plain candidate_packet run, Memo included.
        self.assertEqual(sorted((r.phase, r.actor, r.raw) for r in run.requests),
                         sorted((r.phase, r.actor, r.raw) for r in reference.requests))
        self.assertIn(MEMO, text_content(self.one(run, "executor").body["messages"][0]))
        self.assertEqual(run.orchestrator.expert_context_fallback_count, 1)
        trace = self.traces(run)[0]["collective"]
        self.assertEqual(trace["status"], "memo_only_ready")
        self.assertEqual(trace["available_count"], 3)
        self.assertEqual(trace["expert_context"], {"mode": DEFAULT_VIEW_MODE, "fallback_error": "RuntimeError",
                                                   "requested_mode": "static_shards",
                                                   "assignment_source": "source_profile"})
        record = self.captures(run)[0]
        self.assertIsNone(record["view_private"])
        self.assertEqual(record["status"], "memo_only_ready")
        self.assertEqual(record["memo"]["text"], MEMO)
        for expert in record["experts"]:
            self.assertEqual(expert["input_messages"], self.one(run, "review", expert["actor"]).body["messages"])
        actual = next(e["data"] for e in self.observations(run) if e["event_type"] == "actual_action")
        self.assertTrue(actual["context_view"]["fallback"])
        self.assertEqual(actual["context_view"]["mode"], DEFAULT_VIEW_MODE)
        self.assertEqual(actual["context_view"]["requested_mode"], "static_shards")
        for raw in (run.trace_raw, run.observer_raw):
            self.assertNotIn("PRIVATE_BUILDER_FAILURE_DETAIL", raw)

    async def test_memo_only_consult_records_no_view_delivery(self):
        """D16/D9 disabled (no_candidate arm): a view may be built but is sent to nobody."""
        for mode in VIEW_MODES:
            with self.subTest(mode=mode):
                profile = profiles(mode)
                for actor in CANDIDATES:
                    profile["reviewers"][actor]["enabled"] = False
                run = await self.run_consults(profile)
                self.assertEqual(sorted((r.phase, r.actor) for r in run.requests),
                                 [("executor", "D12"), ("memo", "D12"), ("review", "D13")])
                record = self.captures(run)[0]
                self.assertEqual([e["actor"] for e in record["experts"]], ["D13"])
                self.assertEqual(record["context_view_delivered_to"], [])
                self.assertFalse(record["experts"][0]["received_context_view"])
                self.assertTrue(record["experts"][0]["dispatched"])
                actual = next(e["data"] for e in self.observations(run) if e["event_type"] == "actual_action")
                self.assertIsNone(actual["context_view"]["mode"])
                self.assertEqual(actual["context_view"]["delivered_to"], [])
                self.assertEqual(actual["context_view"]["requested_mode"], mode)
                self.assertEqual(actual["dispatched_members"], ["D13"])
                for fragment in PRIVATE_FRAGMENTS:
                    self.assertNotIn(fragment, run.observer_raw)

    async def test_capture_write_failure_is_fail_open(self):
        reference = await self.run_consults(profiles("full_history"))

        def unwritable(orchestrator, directory):
            target = directory / "capture-is-a-directory"
            target.mkdir()
            orchestrator.expert_io_path = target

        run = await self.run_consults(profiles("full_history"), prepare=unwritable)
        self.assertEqual(run.orchestrator.expert_io_capture_errors, 1)
        self.assertEqual(run.orchestrator.expert_io_capture_count, 0)
        self.assertEqual(run.results[0].status_code, 200)
        self.assertEqual(sorted((r.phase, r.actor, r.raw) for r in run.requests),
                         sorted((r.phase, r.actor, r.raw) for r in reference.requests))


if __name__ == "__main__":
    unittest.main()
