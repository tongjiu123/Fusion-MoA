"""Offline checks for the bounded alternative Harness, not native qualification."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from uuid import uuid4

from controlled_intervention.contracts import FOUR_ARMS, SharedMemo
from qualification.research_probe import assign, continue_branch, mechanism_checks, register, stub_configuration


def response(calls=None, finish=None):
    message = {"role": "assistant", "content": None if calls else "finished",
               "reasoning_content": "fixture reasoning"}
    if calls:
        message["tool_calls"] = calls
    return SimpleNamespace(status_code=200, payload={"choices": [{"message": message,
        "finish_reason": finish or ("tool_calls" if calls else "stop")} ]})


def bash(identifier="next", command="printf observed", **kwargs):
    return {"id": identifier, "type": "function", "function": {"name": "Bash",
        "arguments": json.dumps({"command": command, "timeout": 10000, **kwargs})}}


class FakeSession:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    async def complete(self, body):
        self.requests.append(deepcopy(body))
        return next(self.responses)


class FakeDocker:
    def __init__(self):
        self.calls = []

    def exec(self, container, argv, **kwargs):
        self.calls.append((container, argv, kwargs))
        return SimpleNamespace(returncode=0, stdout="observed\n", stderr="")


class ResearchProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.docker = FakeDocker()
        self.request = {"model": "original-checkpoint", "temperature": .6, "reasoning_effort": "medium",
            "stream": True, "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "messages": [{"role": "system", "content": "preserve"},
                {"role": "user", "content": "current original task"},
                {"role": "assistant", "tool_calls": [bash("done")], "content": ""},
                {"role": "tool", "tool_call_id": "done", "content": "already executed"}]}

    def test_endpoint_rebind_changes_only_transport(self):
        original = {"executor": {"model": "Flash", "base_url": "https://old.invalid"},
                    "analysts": {a: {"model": "original-"+a, "base_url": "https://old.invalid"}
                                 for a in ("D16", "D9", "D13")},
                    "executor_max_tokens": 16384, "proposal_review_profiles": {"thinking": False}}
        result = stub_configuration(original, 32101)
        self.assertEqual(result["executor"]["base_url"], "http://127.0.0.1:32101/stub/D12/v1")
        self.assertEqual(result["analysts"]["D9"]["model"], "original-D9")
        result["executor"]["base_url"] = original["executor"]["base_url"]
        for actor in result["analysts"]:
            result["analysts"][actor]["base_url"] = original["analysts"][actor]["base_url"]
        self.assertEqual(result, original)
        original["executor"]["api_key"] = "must-not-send"
        with self.assertRaisesRegex(ValueError, "credentials"):
            stub_configuration(original, 32101)

    def test_four_arms_registered_once_order_randomized_not_member_selection(self):
        registration = register("capture")
        self.assertEqual(registration["order"], register("other")["order"])
        self.assertEqual(set(registration["order"]), set(FOUR_ARMS))
        self.assertFalse(registration["real_llm"])
        self.assertFalse(registration["training_eligible"])
        self.assertFalse(registration["claude_native_resume"])
        memo = SharedMemo(schema_version="fusion.intervention.memo.v1", memo_id=uuid4(),
            condition="shared_precomputed", content="NEXT ACTION: inspect", finish_reason="stop",
            elapsed_seconds=1, auxiliary_budget_seconds=120, review_budget_seconds=119,
            usage={"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
            source="synthetic_model_transport")
        rows = assign(registration, memo)
        self.assertEqual(len({row.attempt_id for row in rows}), 4)
        self.assertEqual(len({row.block_id for row in rows}), 1)
        self.assertEqual(len({row.memo_id for row in rows}), 1)
        self.assertTrue(all(row.followup_policy == "inherited_auto" for row in rows))
        self.assertEqual([row.marginal_assignment_probability for row in rows], [.25]*4)
        self.assertEqual([row.conditional_assignment_probability for row in rows], [.25, 1/3, .5, 1])

    def test_mechanism_validity_does_not_invent_task_success(self):
        summary = {"assignment": {"members": ["D16"]}, "termination": "completed",
            "receipt": {"consumed": True, "request_index": 1, "dispatch": [{"actor": "D16"}],
                        "candidates": [{"actor": "D16", "status": "ok", "content": "NO_CHANGE"}],
                        "protocol_errors": []},
            "prefix_count": "1", "suffix_count": "1", "unrun_siblings_unchanged": True,
            "official_verifier": {"status": "fail", "reward": 0}}
        self.assertTrue(all(mechanism_checks(summary).values()))
        summary["official_verifier"] = {"status": "unscored", "reward": None}
        self.assertTrue(all(mechanism_checks(summary).values()))
        summary["receipt"]["dispatch"].append({"actor": "D9"})
        self.assertFalse(mechanism_checks(summary)["assigned_dispatch_exact"])

    async def test_actual_external_tool_round_trip_preserves_full_request(self):
        session = FakeSession([response([bash()]), response()])
        before = deepcopy(self.request)
        result = await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(result["termination"], "completed")
        self.assertEqual(self.request, before)
        self.assertEqual(session.requests[0], before)
        second = session.requests[1]
        self.assertEqual({k:v for k,v in second.items() if k != "messages"},
                         {k:v for k,v in before.items() if k != "messages"})
        self.assertEqual(second["messages"][:len(before["messages"])], before["messages"])
        self.assertEqual(second["messages"][-2]["reasoning_content"], "fixture reasoning")
        self.assertEqual(second["messages"][-1]["tool_call_id"], "next")
        self.assertEqual(json.loads(second["messages"][-1]["content"])["stdout"], "observed\n")
        self.assertEqual(self.docker.calls, [("branch", ["bash", "-c", "printf observed"], {"timeout":10.0})])

    async def test_completed_side_effect_not_replayed(self):
        session = FakeSession([response([bash("done")])])
        with self.assertRaisesRegex(ValueError, "side-effect replay"):
            await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(self.docker.calls, [])

    async def test_unsupported_tool_rejects_entire_turn_before_execution(self):
        unsupported = bash("other")
        unsupported["function"]["name"] = "TaskOutput"
        session = FakeSession([response([bash(), unsupported])])
        with self.assertRaisesRegex(ValueError, "only native Bash"):
            await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(self.docker.calls, [])

    async def test_background_or_excessive_timeout_not_silently_approximated(self):
        session = FakeSession([response([bash(run_in_background=True)])])
        with self.assertRaisesRegex(ValueError, "synchronous"):
            await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(self.docker.calls, [])

    async def test_length_not_task_completion_or_executable_partial_call(self):
        session = FakeSession([response(finish="length")])
        result = await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(result["termination"], "censored")
        self.assertEqual(self.docker.calls, [])

    async def test_predeclared_three_request_bound_is_censor_not_fail_reward(self):
        session = FakeSession([response([bash(str(i))]) for i in range(3)])
        result = await continue_branch(session, self.request, self.docker, "branch", self.output)
        self.assertEqual(result["termination"], "censored")
        self.assertEqual(result["model_requests"], 3)
        self.assertNotIn("reward", result)
        self.assertEqual(len(self.docker.calls), 3)


if __name__ == "__main__":
    unittest.main()
