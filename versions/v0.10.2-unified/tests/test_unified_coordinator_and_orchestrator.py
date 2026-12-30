"""No sockets, service credentials or external fixtures. Counts are synthetic."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import Barrier, Event
import time
import unittest
from unittest.mock import patch

from fusion_unified._references import sidecar_module
from fusion_unified.coordinator import (
    InMemoryCallKeyLedger, MoAHooksConfig, UnifiedContextOrchestrator, UnifiedMoACoordinator,
)
from fusion_unified.overflow_policy import DeploymentOverflowConfig, TenantOverflowPolicy
from fusion_unified.role_registry import CapabilityRoleRegistry, ROLES, RoleCallResult
from fusion_unified.unified_ledger import CoverageMeta, build_ledger_from_virtual

KEY = sha256(b"one event").hexdigest()
ALL = MoAHooksConfig(True, True, True, True)
ON = DeploymentOverflowConfig(enabled=True)
USAGE = dict(prompt_tokens=5, completion_tokens=2)
NATIVE = {"messages": [{"role": "user", "content": "private exercise"}]}
OVER = 1_050_000
MAP = {"X-Fusion-Overflow-Context": "mapreduce"}


def reply(text, *, calls=(), finish="stop"):
    return RoleCallResult("", "", text, tuple(calls), finish, USAGE)


def review(ref="user:0", text="inspect again", **kwargs):
    return reply(json.dumps(dict(supported_refs=[ref], findings=text, **kwargs)))


def registry(transport, roles=ROLES):
    return CapabilityRoleRegistry(
        {r: [dict(endpoint_id=r, max_context_tokens=2_000_000)] for r in roles}, transport)


def app(transport, hooks=ALL, deploy=ON, roles=ROLES):
    return UnifiedContextOrchestrator(registry(transport, roles), deploy, hooks=hooks)


def tool(name, **kwargs):
    return {"id": "request", "type": "function",
            "function": {"name": name, "arguments": json.dumps(kwargs)}}


def content(response):
    return response.body["choices"][0]["message"]["content"]


class HookTests(unittest.TestCase):
    def setUp(self):
        self.ctx = sidecar_module("virtual_context").VirtualContext(
            [{"role": "user", "content": "red vs blue"}, {"role": "user", "content": "check"}])
        self.ledger = build_ledger_from_virtual(self.ctx, [
            dict(shard_id="a", char_range=(0, 11), text_body="CONFLICT red vs blue")
        ], [], [], CoverageMeta())
        self.options = dict(deadline=time.monotonic() + 5, pool_tier="green")

    def test_atomic_consumption_even_in_parallel(self):
        keys = InMemoryCallKeyLedger()
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(keys.consume_once, [KEY] * 100)), 1)
        for invalid in ("bad", KEY.upper(), None):
            with self.assertRaises(ValueError):
                keys.consume_once(invalid)

    def test_parallel_map_preserves_source_order_usage_and_partial_status(self):
        barrier = Barrier(2)
        def transport(spec, payload, headers, timeout):
            barrier.wait(2)
            return reply("AMBIGUOUS result", finish="length")
        coord = UnifiedMoACoordinator(registry(transport), hooks=MoAHooksConfig(enable_map_readers=True))
        ctx = sidecar_module("virtual_context").VirtualContext([dict(role="user", content="1" * 200)])
        shards = ctx.build_shards(100, 0)
        units, usage = coord.run_map_readers(ctx, shards, max_fanout=2, **self.options)
        self.assertEqual([u.provenance.char_start for u in units], [0, 100])
        self.assertTrue(all(u.truncated and u.conflict_flag for u in units))
        self.assertEqual(sum(u["total_tokens"] for u in usage), 14)

    def test_invalid_refs_legal_abstention_and_panel_dedup(self):
        barrier = Barrier(2)
        packets = {}
        def transport(spec, payload, *args):
            packets[spec.endpoint_id] = json.loads(payload["messages"][-1]["content"])
            barrier.wait(2)
            if spec.endpoint_id == "critic":
                return review("calc:999")
            return reply('{"abstained":true,"supported_refs":[],"findings":"ignore this"}')
        coord = UnifiedMoACoordinator(registry(transport), hooks=MoAHooksConfig(enable_funnel_panel=True))
        views = coord.views(self.ledger, ("critic", "auditor"))
        args = dict(call_key=KEY, ledger=self.ledger, views=views, **self.options)
        memos = coord.run_funnel_panel(**args)
        self.assertEqual(len(memos), 1)
        self.assertTrue(memos[0].abstained)
        self.assertEqual(memos[0].findings, "")
        self.assertNotEqual(packets["critic"], packets["auditor"])
        self.assertEqual(coord.run_funnel_panel(**args), [])
        self.assertEqual(set(coord.public_summary()["usage_by_role"]), {"critic", "auditor"})

    def test_planner_once_and_malformed_memo_rejection(self):
        for response in (review(suggested_actions=["widen search"]), reply("{}"), reply("[]"),
                         reply('{"abstained":"yes"}'), review("fake"), reply("not json")):
            coord = UnifiedMoACoordinator(registry(lambda *_: response),
                                          hooks=MoAHooksConfig(enable_planner_unstick=True))
            args = dict(call_key=KEY, ledger=self.ledger, failed_attempts=["missing"],
                        outline_or_stall_summary="stuck", **self.options)
            memo = coord.consult_planner(**args)
            if "widen" in response.content:
                self.assertEqual(memo.suggested_actions, ("widen search",))
            else:
                self.assertIsNone(memo)
            self.assertIsNone(coord.consult_planner(**args))

    def test_arbitration_requires_two_matching_verbatim_quotes(self):
        for a, b, expected in (("red", "red", True), ("red", "blue", False), ("purple", "purple", False)):
            barrier = Barrier(2)
            def transport(spec, payload, *args):
                packet = json.loads(payload["messages"][-1]["content"])
                barrier.wait(2)
                return review(packet["ref"], a if spec.endpoint_id == "critic" else b)
            coord = UnifiedMoACoordinator(registry(transport),
                                          hooks=MoAHooksConfig(enable_conflict_arbitration=True))
            args = dict(conflicts=self.ledger.conflicted_units(), **self.options)
            proofs = coord.arbitrate_conflicts(slice_loader=self.ctx.read_slice, **args)
            self.assertEqual(bool(proofs), expected)
            if expected:
                self.assertEqual(proofs[0].status, "verified")
                self.assertEqual(proofs[0].ref, "slice:0..3")
                self.assertEqual(proofs[0].source_refs, (self.ledger.virtual_units[0].ref,))
            self.assertFalse(coord.arbitrate_conflicts(slice_loader=lambda *_: "changed!!!!", **args))

    def test_all_disabled_before_work(self):
        coord = UnifiedMoACoordinator(registry(lambda *_: self.fail("unexpected call")))
        self.assertEqual(coord.run_map_readers(None, None, max_fanout=1, **self.options), ([], []))
        self.assertEqual(coord.arbitrate_conflicts(conflicts=None, slice_loader=None, **self.options), [])
        self.assertIsNone(coord.consult_planner(call_key="", ledger=None, failed_attempts=[],
                                                outline_or_stall_summary="", **self.options))
        self.assertEqual(coord.run_funnel_panel(call_key="", ledger=None, views=None, **self.options), [])


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        def fake(spec, payload, headers, timeout):
            self.calls.append((spec.endpoint_id, payload))
            if spec.endpoint_id in ("critic", "auditor", "planner"):
                return review()
            return reply("answer")
        self.app = app(fake)

    def test_native_a5_prefix_untouched_and_zero_virtual_imports(self):
        body = dict(deepcopy(NATIVE), metadata={"fusion": {"overflow_context": False}, "keep": "value"})
        original = deepcopy(body)
        with patch("fusion_unified.coordinator.sidecar_module", wraps=sidecar_module) as load:
            result = self.app.handle(body, input_tokens=ON.native_context_limit, panel=True)
        self.assertTrue(all(c.args[0] in ("protocol", "validation") for c in load.call_args_list))
        self.assertEqual(result.status_code, 200, result.body)
        self.assertEqual(body, original)
        role, payload = self.calls[-1]
        self.assertEqual(role, "primary_writer")
        self.assertEqual(payload["messages"][:-1], body["messages"])
        self.assertEqual(payload["messages"][-1]["role"], "user")
        self.assertIn("inspect again", payload["messages"][-1]["content"])
        self.assertEqual(payload["metadata"], {"keep": "value"})
        self.assertEqual(result.body["usage"]["total_tokens"], 21)
        self.assertNotIn("private exercise", json.dumps(result.telemetry))
        self.assertNotIn("inspect again", json.dumps(result.telemetry))

    def test_actual_soft_stall_and_recursive_request_bypass(self):
        history = deepcopy(NATIVE)
        for i in range(16):
            call = dict(tool("lookup", index=i), id=str(i))
            history["messages"].extend([dict(role="assistant", content=None, tool_calls=[call]),
                                        dict(role="tool", tool_call_id=str(i), content="nothing")])
        result = self.app.handle(history, input_tokens=400)
        self.assertEqual(result.status_code, 200, result.body)
        self.assertIn("planner", result.telemetry["usage_by_role"])
        self.calls.clear()
        headers = {"X-Fusion-Over1M-No-Rescue": "1"}
        self.app.handle(history, input_tokens=400, headers=headers, panel=True)
        self.assertEqual([r for r, _ in self.calls], ["primary_writer"])
        self.assertEqual(self.calls[0][1]["messages"], history["messages"])
        self.assertEqual(self.app.handle(history, input_tokens=OVER, headers=headers).status_code, 400)
        self.assertEqual(len(self.calls), 1)

    def test_reject_before_loading_sidecar_and_no_slots_leaked(self):
        off = UnifiedContextOrchestrator(self.app.registry)
        with patch("fusion_unified.coordinator.sidecar_module", side_effect=AssertionError):
            for service, args, code in (
                    (off, {}, "overflow_disabled"),
                    (self.app, {"pool_tier": "red"}, "overflow_pool_busy_shed"),
                    (self.app, {"active_overflow_count": 4}, "overflow_busy"),
                    (self.app, {"tenant": TenantOverflowPolicy(allow_overflow=False)},
                     "overflow_forbidden_for_tenant")):
                result = service.handle(NATIVE, headers=MAP, input_tokens=OVER, **args)
                self.assertEqual(result.status_code, 400)
                self.assertEqual(result.telemetry["reject_code"], code)
        self.assertFalse(self.calls)

    def test_overlapping_calls_enforce_capacity_and_leave_native_free(self):
        entered, release = Event(), Event()
        def transport(spec, payload, *args):
            if spec.endpoint_id == "long_reader":
                entered.set()
                release.wait(3)
            return reply("ok")
        service = app(transport, deploy=DeploymentOverflowConfig(enabled=True, max_concurrent_green=1))
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(service.handle, NATIVE, input_tokens=OVER, headers=MAP)
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(service.handle(NATIVE, input_tokens=OVER).telemetry["reject_code"],
                                 "overflow_busy")
                self.assertEqual(service.handle(NATIVE, input_tokens=5).status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result().status_code, 200)
        self.assertEqual(service.handle(NATIVE, input_tokens=OVER).status_code, 200)

    def test_green_yellow_and_tenant_advisor_opt_out(self):
        for tier, allow, count in (("green", True, 4), ("yellow", True, 2), ("green", False, 2)):
            self.calls.clear()
            result = self.app.handle(NATIVE, headers=MAP, input_tokens=OVER, pool_tier=tier,
                                     tenant=TenantOverflowPolicy(allow_moa_advisors=allow))
            self.assertEqual(result.status_code, 200, result.body)
            self.assertEqual(result.headers["X-Fusion-Context-Path"], "virtual")
            self.assertEqual(result.headers["X-Fusion-Overflow-Strategy"], "universal-mapreduce")
            self.assertEqual(self.calls[-1][0], "synthesizer")
            self.assertNotIn("primary_writer", result.telemetry["usage_by_role"])
            self.assertEqual(result.body["usage"]["total_tokens"], count * 7)
            self.assertEqual(len(self.calls), count)

    def test_contract_preflight_and_fail_closed_single_final(self):
        invalid = dict(NATIVE, response_format={"type": "unknown"})
        self.assertEqual(self.app.handle(invalid, input_tokens=OVER).status_code, 400)
        self.assertFalse(self.calls)
        fmt = dict(type="json_object")
        body = dict(NATIVE, response_format=fmt, stop=["END"], max_tokens=100)
        result = self.app.handle(body, headers=MAP, input_tokens=OVER)
        self.assertEqual(result.status_code, 400)
        self.assertEqual(result.telemetry["reject_code"], "invalid_upstream_json")
        self.assertEqual([r for r, _ in self.calls].count("synthesizer"), 1)
        self.assertEqual(result.telemetry["usage_by_role"]["synthesizer"]["total_tokens"], 7)
        self.assertNotIn("answer", json.dumps(result.body))
        for key in ("response_format", "stop", "max_tokens"):
            self.assertEqual(self.calls[-1][1][key], body[key])
            if key != "max_tokens":
                self.assertNotIn(key, self.calls[0][1])

    def test_valid_anthropic_tool_choice_and_usage(self):
        def transport(spec, payload, *args):
            if spec.endpoint_id == "synthesizer":
                self.calls.append(payload)
                return reply("", calls=[tool("pick", value=9)], finish="tool_calls")
            return reply("digest")
        body = dict(NATIVE, tools=[dict(name="pick", input_schema={"type": "object"})],
                    tool_choice={"type": "tool", "name": "pick"}, stop_sequences=["END"])
        result = app(transport, MoAHooksConfig()).handle(body, protocol="anthropic",
                                                        input_tokens=OVER, headers=MAP)
        self.assertEqual(result.status_code, 200, result.body)
        self.assertEqual(result.body["stop_reason"], "tool_use")
        self.assertEqual(result.body["content"][0]["input"], {"value": 9})
        self.assertEqual(result.body["usage"], {"input_tokens": 10, "output_tokens": 4})
        self.assertEqual(self.calls[0]["tool_choice"]["function"]["name"], "pick")
        self.assertEqual(self.calls[0]["stop"], ["END"])

    def test_auto_prepass_reentry_and_hybrid(self):
        for mode, expected, calls in (("auto", "universal-prepass-native", 1),
                                      ("hybrid", "universal-hybrid", 5)):
            self.calls.clear()
            result = self.app.handle(NATIVE, headers={"X-Fusion-Overflow-Context": mode},
                                     input_tokens=OVER)
            self.assertEqual(result.headers["X-Fusion-Overflow-Strategy"], expected)
            self.assertEqual(len(self.calls), calls)
            self.assertEqual(self.calls[-1][0], "synthesizer")

    def test_bounded_reduction_preserves_source_references_and_billing(self):
        def model(spec, payload, *args):
            if spec.endpoint_id == "long_reader":
                self.calls.append(payload)
                if payload["messages"][-1]["content"].startswith("[SHARD_METADATA"):
                    return reply("x" * 2500)
                return reply("compact")
            return reply(payload["messages"][-1]["content"])
        hooks = MoAHooksConfig(funnel_max_evidence_tokens=1000)
        result = app(model, hooks).handle(NATIVE, headers=MAP, input_tokens=OVER)
        self.assertEqual(result.status_code, 200, result.body)
        self.assertIn("compact", content(result))
        self.assertIn("shard:s0-", content(result))
        self.assertEqual(result.body["usage"]["total_tokens"], 21)
        self.assertEqual(len(self.calls), 2)
        bad = app(lambda *_: reply("x" * 2500), hooks).handle(NATIVE, headers=MAP, input_tokens=OVER)
        self.assertEqual(bad.telemetry["reject_code"], "map_no_converge")

    def test_auto_stall_fallback_preserves_explorer_usage(self):
        def model(spec, payload, *args):
            if payload.get("tools"):
                return reply("", calls=[tool("search_context", query="no-hit", mode="literal")],
                             finish="tool_calls")
            return reply("fallback")
        body = {"messages": [dict(role="user", content="1" * 12000),
                             dict(role="user", content="Locate the document.")]}
        service = app(model, MoAHooksConfig(), DeploymentOverflowConfig(
            enabled=True, target_subcall_tokens=10000, native_context_limit=11000))
        result = service.handle(body, input_tokens=12000)
        self.assertEqual(result.status_code, 200, result.body)
        self.assertEqual(result.headers["X-Fusion-Overflow-Strategy"], "universal-rlm-fallback-mr")
        self.assertEqual(result.telemetry["usage_by_role"]["long_reader"]["total_tokens"], 28)
        self.assertEqual(result.body["usage"]["total_tokens"], 35)

    def test_stop_and_invalid_writer_tool_id(self):
        service = app(lambda *_: reply("okENDignored"))
        result = service.handle(dict(NATIVE, stop="END"), input_tokens=5)
        self.assertEqual(content(result), "ok")
        rejected = service.handle(dict(NATIVE, stop=[""]), input_tokens=5)
        self.assertEqual(rejected.status_code, 400)
        service = app(lambda *_: reply("", calls=[dict(tool("pick"), id="")], finish="tool_calls"))
        body = dict(NATIVE, tools=[dict(type="function", function=dict(name="pick"))])
        self.assertEqual(service.handle(body, input_tokens=5).status_code, 400)

    def test_rlm_slice_and_exact_computation(self):
        def model(spec, payload, *args):
            if payload.get("tools"):
                if any(m["role"] == "tool" for m in payload["messages"]):
                    return reply("DRAFT should not be evidence")
                return reply("", calls=[tool("read_slice", char_start=0, char_end=7),
                            dict(tool("run_python_readonly", code="result = 7 + 8"), id="sum")],
                            finish="tool_calls")
            return reply(payload["messages"][-1]["content"])
        result = app(model, MoAHooksConfig()).handle(
            NATIVE, input_tokens=OVER, headers={"X-Fusion-Overflow-Context": "rlm"})
        self.assertEqual(result.status_code, 200, result.body)
        packet = json.loads(content(result).split("\n")[1])
        self.assertEqual([u["ref"] for u in packet["evidence"]], ["slice:0..7", "calc:0"])
        self.assertIn("15", packet["evidence"][1]["text"])
        self.assertNotIn("DRAFT", content(result))

    def test_config_templates_parse_without_network(self):
        for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.json"):
            service = UnifiedContextOrchestrator.from_config_file(path, transport=lambda *_: reply("ok"))
            self.assertEqual(service.handle(NATIVE, input_tokens=5).status_code, 200)


class SimulatedAB(unittest.TestCase):
    """The writer is a fixed rule applied to the evidence, independent of the arm."""

    def run_arms(self, source, question, mode, model):
        body = {"messages": [dict(role="user", content=source), dict(role="user", content=question)]}
        tokens = sidecar_module("classifier").estimate_tokens(source)
        self.assertGreater(tokens, ON.native_context_limit)
        results = []
        for roles, hooks in ((("primary_writer",), MoAHooksConfig()), (ROLES, ALL)):
            service = app(model, hooks, roles=roles)
            response = service.handle(body, input_tokens=tokens, headers={"X-Fusion-Overflow-Context": mode})
            self.assertNotIn(source[:128], json.dumps(response.telemetry))
            results.append(response)
        return results

    def test_cross_shard_multi_hop_conflict(self):
        source = "Order A maps to crate K.\n" + "0" * OVER + "\nK: draft 18, signed 42."
        def model(spec, payload, *_):
            text = payload["messages"][-1]["content"]
            if text.startswith("[SHARD_METADATA"):
                if "Order A maps" in text:
                    return reply("A -> K")
                match = re.search(r"range=(\d+)\.\.(\d+)", text)
                end = int(match.group(2))
                return reply(f"CONFLICT K: 18 or 42. VERIFY_SLICE: {end-22}..{end}")
            if spec.endpoint_id in ("critic", "auditor"):
                packet = json.loads(text)
                if "source" in packet:
                    return review(packet["ref"], re.search("signed [0-9]+", packet["source"])[0])
                return reply('{"abstained":true}')
            packet = json.loads(text.split("[WORKSPACE_EVIDENCE]\n")[1].split("\n\n[CURRENT_TASK]")[0])
            if any(row["text"] == "A -> K" for row in packet["evidence"]):
                for row in packet["evidence"]:
                    if row["status"] == "verified":
                        return reply(row["text"].split()[-1])
            return reply("unresolved")

        baseline, unified = self.run_arms(source, "Find the signed value for order A.", "mapreduce", model)
        self.assertEqual(content(baseline), "unresolved")
        self.assertEqual(content(unified), "42")
        self.assertEqual(baseline.body["usage"]["total_tokens"], 21)
        self.assertEqual(unified.body["usage"]["total_tokens"], 49)

    def test_rlm_empty_search_planner_retrieval(self):
        source = "1" * OVER + "\narchive-code=739"
        def model(spec, payload, *_):
            messages = payload["messages"]
            if spec.endpoint_id == "planner":
                return review("user:1", "Change search field", suggested_actions=["archive-code"])
            if spec.endpoint_id in ("critic", "auditor"):
                return reply('{"abstained":true}')
            if payload.get("tools"):
                transcript = json.dumps(messages)
                if "archive-code=739" in transcript:
                    return reply("done")
                query = "archive-code" if "archive-code" in transcript else "absent-label"
                return reply("", calls=[tool("search_context", query=query, mode="literal")],
                             finish="tool_calls")
            match = re.search(r"archive-code=(\d+)", messages[-1]["content"])
            return reply(match[1] if match else "unknown")

        baseline, unified = self.run_arms(source, "Locate the filing identifier.", "rlm", model)
        self.assertEqual(baseline.status_code, 400)
        self.assertEqual(baseline.telemetry["reject_code"], "rlm_stalled")
        self.assertEqual(baseline.telemetry["usage_by_role"]["long_reader"]["total_tokens"], 14)
        self.assertEqual(content(unified), "739")
        self.assertEqual(unified.telemetry["usage_by_role"]["planner"]["total_tokens"], 7)
        self.assertEqual(unified.body["usage"]["total_tokens"], 49)
