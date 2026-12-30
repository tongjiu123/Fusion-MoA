"""Logical-role views with a hard limit on the complete JSON user packet."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Mapping, Sequence

from ._references import native_module
from .unified_ledger import EvidenceLedger

SHARD_VERSION = "static_shards.v3"
VIEW_SCHEMA_VERSION = "expert_context_view.v3"
ROLE_SHARD_BINDINGS = {
    "native_history": {
        "critic": ("implementation", "state_constraint"),
        "implementation_analyst": ("implementation", "state_constraint"),
        "planner": ("exploration", "state_constraint"),
        "exploration_analyst": ("exploration", "state_constraint"),
        "auditor": ("state_constraint",),
    },
    "virtual_context": {
        "critic": ("cross_shard_synthesis",),
        "auditor": ("constraint_audit",),
        "planner": ("workspace_outline",),
    },
}


@dataclass(frozen=True)
class RoleViewBudget:
    max_chars: int = 24_000
    max_result_chars: int = 4_000
    max_lines_per_shard: int = 40
    target_model_max_context: int = 98_000
    target_model_max_context_chars: int | None = None

    @property
    def limit(self):
        # Without a tokenizer, allow at most one character per context token.
        chars = self.target_model_max_context_chars
        return min(self.max_chars, self.target_model_max_context if chars is None else chars)


@dataclass
class ExpertViews:
    mode: str
    context_by_role: dict[str, dict] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def public_summary(self):
        # No caller-controlled labels, refs, hashes, endpoint IDs or packet text.
        return {
            "schema_version": VIEW_SCHEMA_VERSION, "shard_version": SHARD_VERSION,
            "mode": self.mode, "ledger": self.meta["ledger"],
            "roles": {role: {"packet_chars": info["packet_chars"],
                             "clamped": info["clamped"]}
                      for role, info in self.meta["roles"].items()},
        }


@dataclass(frozen=True)
class VirtualShard:
    shard_type: str
    evidence_refs: tuple[str, ...]


def build_shards(ledger: EvidenceLedger):
    if ledger.origin == "native_history":
        return native_module("shards").build_shards(ledger)
    requirements = tuple(u.ref for u in ledger.requirements)
    units = ledger.virtual_units
    groups = {
        "cross_shard_synthesis": tuple(u.ref for u in units
            if u.kind in ("virtual_shard_digest", "virtual_slice") or u.conflict_flag),
        "constraint_audit": requirements + tuple(u.ref for u in units if u.kind == "virtual_compute"),
        "workspace_outline": requirements,
    }
    return {name: VirtualShard(name, refs) for name, refs in groups.items()}


def _native_packet(ledger, role, mode, budget):
    """Resolve the old allocation by its duties without mutating module globals."""
    views = native_module("views")
    binding = ROLE_SHARD_BINDINGS[ledger.origin][role]
    actor = next((name for name, shards in views.DEFAULT_ACTOR_SHARDS.items()
                  if shards == binding), role)
    budgets = None if mode == "candidate_packet" else {
        mode: {"max_chars": budget.limit, "max_result_chars": budget.max_result_chars,
               "max_lines_per_shard": budget.max_lines_per_shard}}
    result = views.build_expert_views(
        mode, *ledger._native_history, actors=(actor,), budgets=budgets,
        baseline_packet=native_module("proposal_review").independent_packet)
    return result.context_by_actor[actor]


def _size(packet):
    return len(json.dumps(packet, allow_nan=False))


def _add_text(packet, rows, row, text, limit):
    """Fit the text using the actual escaped JSON size, keeping the ref atomic."""
    rows.append(row)
    row["text"] = text
    if _size(packet) <= limit:
        return True
    row["text"] = ""
    remaining = limit - _size(packet)
    if remaining < 1:
        rows.pop()
        return False
    low, high = 0, min(remaining, len(text))
    while low < high:
        n = (low + high + 1) // 2
        if _size(text[:n]) - 2 <= remaining:
            low = n
        else:
            high = n - 1
    row["text"] = text[:low]
    return False


def _compact_packet(ledger, roles_shards, cards, budget, limit, mode):
    """Bound virtual evidence and native packets whose mandatory v2 fields overflow."""
    packet = {"shards": roles_shards, "claims": [], "truncated": True}
    if _size(packet) > limit:
        return {}, True
    truncated = ledger.origin == "native_history"
    if "constraint_audit" in roles_shards:
        coverage = asdict(ledger.coverage)
        packet["coverage"] = coverage
        if _size(packet) > limit:
            truncated = True
            coverage["omitted_count"] = len(coverage.pop("omitted_ranges"))
            coverage["unverified_count"] = len(coverage.pop("unverified_slices"))
            if _size(packet) > limit:
                del packet["coverage"]
    by_ref = ledger.by_ref
    selected = []
    if ledger.origin == "native_history":
        selected.extend(reversed(ledger.latest_batch_refs))
    if mode == "full_history":
        selected.extend(u.ref for u in reversed(ledger.exchanges))
    elif mode != "candidate_packet":
        for name in roles_shards:
            refs = list(cards[name].evidence_refs)
            if ledger.origin == "native_history":
                refs.reverse()
            else:
                # Prefer resolutions and disputes even when they occur in later shards.
                refs.sort(key=lambda ref: (by_ref[ref].status != "verified",
                                           not by_ref[ref].conflict_flag))
            truncated |= len(refs) > budget.max_lines_per_shard
            selected.extend(refs[:budget.max_lines_per_shard])
    order = dict.fromkeys([*(u.ref for u in reversed(ledger.requirements)), *selected])
    for ref in order:
        unit = by_ref[ref]
        text = unit.text_body or (unit.observation_line() if unit.kind == "tool_exchange"
                                  else unit.first_line)
        row = {"ref": ref, "status": unit.status}
        if unit.exact_values:
            row["exact_values"] = unit.exact_values
        if unit.source_refs:
            row["source_refs"] = unit.source_refs
        body = text[:budget.max_result_chars]
        if not _add_text(packet, packet["claims"], row, body, limit):
            truncated = True
            break
        truncated |= len(body) != len(text) or unit.truncated
    if "workspace_outline" in roles_shards:
        packet["outline"] = []
        if _size(packet) > limit:
            del packet["outline"]
            truncated = True
        else:
            for line in ledger.workspace_outline:
                packet["outline"].append(line)
                if _size(packet) > limit:
                    packet["outline"].pop()
                    truncated = True
                    break
    if not truncated:
        del packet["truncated"]
    return packet, truncated


def build_role_views(ledger: EvidenceLedger, roles: Sequence[str], *, mode="static_shards",
                     budgets_by_role: Mapping[str, RoleViewBudget] | None = None) -> ExpertViews:
    if mode not in ("candidate_packet", "full_history", "static_shards", "virtual_funnel"):
        raise ValueError("invalid view mode")
    if ledger.origin == "virtual_context":
        mode = "virtual_funnel"
    elif mode == "virtual_funnel":
        raise ValueError("expected virtual evidence")
    views = ExpertViews(mode, meta={"ledger": ledger.summary(), "roles": {}})
    cards = build_shards(ledger)
    for role in dict.fromkeys(roles):
        binding = ROLE_SHARD_BINDINGS[ledger.origin].get(role)
        if not binding:
            raise ValueError("unrecognized expert role")
        budget = (budgets_by_role or {}).get(role, RoleViewBudget())
        limit = min(budget.limit, 7999) if "workspace_outline" in binding else budget.limit
        if limit < 2:  # Even an empty JSON object would overflow.
            continue
        if budget.max_result_chars < 0 or budget.max_lines_per_shard < 0:
            raise ValueError("invalid view budget")
        packet = None
        if ledger.origin == "native_history" and ledger._native_history != ((), ()):
            packet = _native_packet(ledger, role, mode, budget)
        clamped = False
        if packet is None or _size(packet) > limit:
            packet, clamped = _compact_packet(ledger, binding, cards, budget, limit, mode)
        views.context_by_role[role] = packet
        views.meta["roles"][role] = {"packet_chars": _size(packet), "clamped": clamped}
    return views
