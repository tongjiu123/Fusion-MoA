import json
import unittest
from dataclasses import asdict
from hashlib import sha256

from fusion_unified._references import native_module, sidecar_module
from fusion_unified.unified_ledger import (
    LEDGER_VERSION, CoverageMeta, build_ledger_from_native, build_ledger_from_virtual,
)
from fusion_unified.unified_views import (
    ROLE_SHARD_BINDINGS, SHARD_VERSION, VIEW_SCHEMA_VERSION, RoleViewBudget,
    build_role_views, build_shards,
)


def history():
    messages = [{"role": "user", "content": "private task marker"}]
    for ident, cmd, result in [
        ("opaque-id", "python -c 'print(1 > 2)'", "False"),
        ("write", "echo hi > /tmp/state", "ok"),
        ("read", "cat /tmp/state", "hi"),
        ("inspect", "cat <<'END'\nrm /tmp/state\nEND", "missing"),
        ("opaque-id", "pytest -q", "Error: private observation marker"),
    ]:
        call = {"id": ident, "type": "function",
                "function": {"name": "Bash", "arguments": json.dumps({"command": cmd})}}
        messages.extend([{"role": "assistant", "content": None, "tool_calls": [call]},
                         {"role": "tool", "tool_call_id": ident, "content": result}])
    return messages


class NativeParityTests(unittest.TestCase):
    def test_shell_surface_unmatched_duplicate_and_compacted_history(self):
        raw = history()
        raw.append({"role": "tool", "content": "unmatched"})
        for messages in (raw, raw[3:], raw[:-1]):
            expected = native_module("ledger").build_ledger(messages, raw)
            ledger = build_ledger_from_native(messages, raw)
            self.assertEqual(ledger.origin, "native_history")
            self.assertEqual(ledger.all_evidence_refs(), tuple(expected.by_ref))
            for ref, old in expected.by_ref.items():
                unit = ledger.by_ref[ref]
                self.assertEqual({k: getattr(unit, k) for k in vars(old)}, vars(old))
                self.assertEqual(unit.metadata(), old.metadata())
                self.assertEqual(unit.observation_line(), old.observation_line())
            self.assertEqual(ledger.latest_batch_refs, expected.latest_batch_refs)
            self.assertEqual(ledger.duplicate_call_ids, expected.duplicate_call_ids)
            self.assertEqual(ledger.unmatched_tool_results, expected.unmatched_tool_results)
            self.assertEqual(ledger.modified_paths(), expected.modified_paths())
            baseline = native_module("shards").build_shards(expected)
            self.assertEqual(build_shards(ledger), baseline)
            self.assertEqual(ledger.summary()["ledger_version"], LEDGER_VERSION)

    def test_reference_packets_all_modes_and_compact(self):
        old = native_module("views")
        raw = history()
        bindings = ROLE_SHARD_BINDINGS["native_history"]
        actors = {owned: actor for actor, owned in old.DEFAULT_ACTOR_SHARDS.items()}
        for messages in (raw, raw[-2:]):
            for mode in old.VIEW_MODES:
                expected = old.build_expert_views(
                    mode, messages, raw, actors=(*actors.values(), "auditor"),
                    baseline_packet=native_module("proposal_review").independent_packet)
                views = build_role_views(build_ledger_from_native(messages, raw), bindings, mode=mode)
                for role, owned in bindings.items():
                    self.assertEqual(views.context_by_role[role],
                                     expected.context_by_actor[actors.get(owned, role)])
                public = json.dumps(views.public_summary())
                for marker in ("opaque-id", "/tmp/state", "private", "tool:"):
                    self.assertNotIn(marker, public)

    def test_latest_batch_and_user_are_included_in_hard_limit(self):
        messages = history()
        messages[0]["content"] = "原文\n" * 10000
        messages[-1]["content"] = "X" * 10000
        ledger = build_ledger_from_native(messages, messages)
        for mode in native_module("views").VIEW_MODES:
            for cap in (2, 64, 500, 2048):
                views = build_role_views(ledger, ["critic"], mode=mode, budgets_by_role={
                    "critic": RoleViewBudget(target_model_max_context_chars=cap)})
                packet = views.context_by_role["critic"]
                self.assertLessEqual(len(json.dumps(packet)), cap)
                if cap >= 500:
                    self.assertIn("user:0", json.dumps(packet))
                self.assertTrue(views.public_summary()["roles"]["critic"]["clamped"])


class VirtualEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.context = sidecar_module("virtual_context").VirtualContext([
            {"role": "system", "content": "private instruction"},
            {"role": "user", "content": "first\nprivate slice\nvalue 22"},
            {"role": "user", "content": "private question"},
        ])
        self.digest = {"shard_id": "a", "char_range": (0, 19), "digest": "CONFLICT 21/22",
                       "exact_values": ["21", "22"], "truncated": True}
        self.slice = self.context.read_slice(6, 19, metadata=True)
        self.coverage = CoverageMeta(shard_count=1, partial_truncated_shards=1,
                                     omitted_ranges=((22, 25),))
        self.ledger = build_ledger_from_virtual(
            self.context, [self.digest], [self.slice, self.slice],
            [{"output": 22, "source_refs": ["slice:6..19"]}], self.coverage)

    def test_coordinates_values_conflicts_and_duplicate_read(self):
        ledger = self.ledger
        self.assertEqual(ledger.origin, "virtual_context")
        self.assertEqual(ledger.all_evidence_refs(), (
            "user:1", "user:2", "shard:a@0..19", "slice:6..19", "calc:0"))
        digest, segment, calc = ledger.virtual_units
        self.assertEqual(ledger.conflicted_units(), [digest])
        self.assertTrue(digest.truncated)
        self.assertEqual(digest.exact_values, ("21", "22"))
        self.assertEqual(digest.status, "conflicted")
        self.assertEqual(segment.text_body, "private slice")
        self.assertEqual(segment.provenance.line_start, 2)
        self.assertEqual(segment.provenance.line_end, 2)
        self.assertEqual(segment.provenance.source_sha256, sha256(b"private slice").hexdigest())
        self.assertEqual(calc.text_body, "22")
        self.assertEqual(calc.source_refs, (segment.ref,))
        self.assertNotIn("private", json.dumps(ledger.summary()))

    def test_invalid_provenance_never_becomes_a_verbatim_unit(self):
        for row in (dict(self.slice, text="fabricated"), dict(self.slice, char_start=-1),
                    dict(self.slice, actual_end=100), dict(self.slice, actual_end=3)):
            with self.assertRaises(ValueError):
                build_ledger_from_virtual(self.context, [], [row], [], self.coverage)

    def test_shards_differ_and_summary_only_exposes_counters(self):
        roles = ["critic", "auditor", "planner"]
        views = build_role_views(self.ledger, roles, mode="virtual_funnel")
        critic, auditor, planner = (json.dumps(views.context_by_role[r]) for r in roles)
        self.assertIn("private slice", critic)
        self.assertIn("shard:a@0..19", critic)
        self.assertNotIn("calc:0", critic)
        self.assertIn("calc:0", auditor)
        self.assertIn("partial_truncated_shards", auditor)
        self.assertNotIn("private slice", auditor)
        self.assertIn("workspace_outline", planner)
        self.assertIn("private question", planner)
        self.assertNotIn("calc:0", planner)
        self.assertLess(len(planner), 8000)
        public = views.public_summary()
        self.assertEqual(public["schema_version"], VIEW_SCHEMA_VERSION)
        self.assertEqual(public["shard_version"], SHARD_VERSION)
        for marker in ("private", "user:", "CONFLICT", "shard:", "slice:", "calc:"):
            self.assertNotIn(marker, json.dumps(public))

    def test_limit_uses_serialized_size_and_role_window(self):
        self.ledger.virtual_units[0].text_body = '引号"\\\n' * 20000
        budgets = {
            "critic": RoleViewBudget(max_chars=2048, target_model_max_context=400),
            "auditor": RoleViewBudget(max_chars=210, target_model_max_context=300),
            "planner": RoleViewBudget(max_chars=75000, target_model_max_context=75000),
        }
        views = build_role_views(self.ledger, budgets, budgets_by_role=budgets)
        for name, packet in views.context_by_role.items():
            self.assertLessEqual(len(json.dumps(packet)), budgets[name].limit)
        self.assertIn("shard:a@0..19", json.dumps(views.context_by_role["critic"]))
        self.assertTrue(views.public_summary()["roles"]["critic"]["clamped"])

    def test_late_conflict_precedes_routine_claims_at_line_cap(self):
        earlier = dict(self.digest, shard_id="early", digest="routine")
        ledger = build_ledger_from_virtual(self.context, [earlier, self.digest], [], [], self.coverage)
        views = build_role_views(ledger, ["critic"], budgets_by_role={
            "critic": RoleViewBudget(max_lines_per_shard=1)})
        packet = json.dumps(views.context_by_role["critic"])
        self.assertIn("shard:a@0..19", packet)
        self.assertNotIn("shard:early", packet)

    def test_byte_capped_sidecar_read_uses_actual_end(self):
        ctx = sidecar_module("virtual_context").VirtualContext(
            [{"role": "user", "content": "原" * 50000}])
        read = ctx.read_slice(0, 50000, metadata=True)
        self.assertTrue(read["has_more"])
        ledger = build_ledger_from_virtual(ctx, [], [read], [], CoverageMeta())
        unit = ledger.virtual_units[0]
        self.assertTrue(unit.truncated)
        self.assertEqual(unit.ref, f"slice:0..{len(read['text'])}")
        self.assertEqual(unit.text_body, ctx.text[:read["actual_end"]])

    def test_large_user_input_is_not_copied_into_requirements(self):
        ctx = sidecar_module("virtual_context").VirtualContext(
            [{"role": "user", "content": "A" * 50000 + " what is the total?"}])
        ledger = build_ledger_from_virtual(ctx, [], [], [], CoverageMeta())
        self.assertLess(len(json.dumps(asdict(ledger), default=list)), 16000)
        self.assertIn("what is the total?", ledger.requirements[-1].text_body)
