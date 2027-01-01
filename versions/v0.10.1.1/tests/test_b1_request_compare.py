"""CPU-only B1a request/receipt qualification; no model or container execution."""

from copy import deepcopy
import json
import unittest

from qualification.request_compare import compare_requests, qualify_side_effect_receipt


def request(protocol):
    if protocol == "anthropic":
        messages = [{"role": "user", "content": "PRIVATE_TASK"},
                    {"role": "assistant", "content": [{"type": "tool_use", "id": "call1",
                        "name": "Bash", "input": {"command": "PRIVATE_COMMAND"}}]},
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call1",
                        "content": "PRIVATE_RESULT"}]}]
    else:
        messages = [{"role": "user", "content": "PRIVATE_TASK"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "call1",
                        "type": "function", "function": {"name": "Bash", "arguments": "PRIVATE_ARGS"}}]},
                    {"role": "tool", "tool_call_id": "call1", "content": "PRIVATE_RESULT"}]
    return {"system": "PRIVATE_SYSTEM", "model": "frozen-model", "messages": messages,
            "tools": [{"name": "Bash", "description": "PRIVATE_TOOL"}], "temperature": .6,
            "max_tokens": 16384, "metadata": {"task_id": "parent-id"}}


class RequestCompareTests(unittest.TestCase):
    def test_exact_comparison_and_structure_for_each_protocol(self):
        for protocol in ("anthropic", "openai_chat"):
            with self.subTest(protocol=protocol):
                body = request(protocol)
                report = compare_requests(body, deepcopy(body), protocol=protocol)
                self.assertTrue(report["equivalent"])
                self.assertEqual(report["captured_structure"]["tool_calls"], 1)
                self.assertEqual(report["captured_structure"]["tool_results"], 1)
                self.assertTrue(report["captured_structure"]["prior_assistant_present"])
                self.assertFalse(report["environment_restoration_proven"])
                self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_explicit_opaque_identity_only_and_no_mutation(self):
        original = request("anthropic")
        recovered = deepcopy(original)
        recovered["metadata"]["task_id"] = "branch-id"
        before = deepcopy((original, recovered))
        report = compare_requests(original, recovered, protocol="anthropic",
            identity_changes={"/metadata/task_id": ("parent-id", "branch-id")},
            captured_ref="private/captured.json", recovered_ref="private/branch.json")
        self.assertTrue(report["equivalent"])
        self.assertEqual((original, recovered), before)
        self.assertNotIn("branch-id", json.dumps(report))
        self.assertFalse(compare_requests(original, recovered, protocol="anthropic")["equivalent"])

    def test_semantic_exemptions_missing_ids_and_wrong_pair_rejected(self):
        body = request("anthropic")
        for changes in ({"/system": ("a", "b")}, {"/messages/1/content/0/id": ("a", "b")},
                        {"/metadata/task_id": ("wrong", "parent-id")},
                        {"/metadata/session_id": ("a", "b")},
                        {"/metadata/task_id": ('{"session":"x"}', "branch")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                compare_requests(body, body, protocol="anthropic", identity_changes=changes)

    def test_reports_system_tools_sampling_and_history_without_values(self):
        body = request("anthropic")
        changed = deepcopy(body)
        changed["system"] += "CHANGED_SECRET"
        changed["tools"][0]["description"] += "CHANGED_SECRET"
        changed["temperature"] = .3
        changed["messages"].append({"role": "user", "content": "CHANGED_SECRET continue"})
        report = compare_requests(body, changed, protocol="anthropic")
        self.assertFalse(report["equivalent"])
        self.assertEqual({d["category"] for d in report["differences"]},
                         {"system", "tool_definitions", "sampling_or_budget", "history"})
        self.assertNotIn("SECRET", json.dumps(report))
        self.assertNotIn("PRIVATE_", json.dumps(report))

    def test_json_pointer_escaping_type_and_null_missing(self):
        report = compare_requests({"metadata": {"a/b~c": 1}, "temperature": 1, "x": None},
                                  {"metadata": {"a/b~c": 2}, "temperature": True}, protocol="openai_chat")
        changes = {item["pointer"]: item["kind"] for item in report["differences"]}
        self.assertEqual(changes["/metadata/a~1b~0c"], "value_changed")
        self.assertEqual(changes["/temperature"], "type_changed")
        self.assertEqual(changes["/x"], "removed")

    def test_openai_system_message_and_removed_tool_result(self):
        body = request("openai_chat")
        body["messages"].insert(0, {"role": "system", "content": "PRIVATE_POLICY"})
        changed = deepcopy(body)
        changed["messages"][0]["content"] = "CHANGED"
        changed["messages"].pop()
        report = compare_requests(body, changed, protocol="openai_chat")
        self.assertEqual(report["differences"][0]["category"], "system")
        self.assertFalse(report["recovered_structure"]["tool_result_present"])

    def test_invalid_protocol_or_non_json_rejected(self):
        for body in ({"x": float("nan")}, {1: "x"}, {"x": (1, 2)}, []):
            with self.subTest(body=body), self.assertRaises(ValueError):
                compare_requests(body, {}, protocol="anthropic")
        with self.assertRaises(ValueError):
            compare_requests({}, {}, protocol="cross_protocol")

    def test_receipts_distinguish_duplicate_missing_inflight_and_unknown(self):
        receipt = {"source_kind": "external_execution_receipt", "expected_prefix_executions": 1,
                   "observed_prefix_executions": 1, "pending_tool_operations": 0,
                   "private_tool_output": "PRIVATE_RESULT"}
        for changes, expected in (({}, "prefix_count_preserved"),
            ({"observed_prefix_executions": 2}, "duplicate_prefix_execution"),
            ({"observed_prefix_executions": 0}, "missing_prefix_execution"),
            ({"pending_tool_operations": 1}, "tools_in_flight"),
            ({"source_kind": "model_claim"}, "unknown"),
            ({"observed_prefix_executions": True}, "unknown")):
            report = qualify_side_effect_receipt({**receipt, **changes}, receipt_ref="private/receipt.json")
            self.assertEqual(report["status"], expected)
            self.assertNotIn("PRIVATE_RESULT", json.dumps(report))
        self.assertEqual(qualify_side_effect_receipt(None)["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
