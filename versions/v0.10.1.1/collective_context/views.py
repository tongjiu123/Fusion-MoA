"""Per-expert context views for the read-only D16/D9 candidate channel.

Only the *user-message packet* of the candidate experts changes between modes.
Their system instruction and role contract (``INDEPENDENT_INSTRUCTION`` +
``INDEPENDENT_ROLES``) stay byte-identical, so a view is not confounded with a
prompt change. D12's full effective history, tool definitions and output
ownership, the Memo, D13, budgets, sampling and the consult schedule are not
touched by this module.

Modes (M2-C1 conditions):

``candidate_packet``  The v0.10.0.1 Independent Candidate packet, produced by the
                      original ``independent_packet`` and therefore byte-identical
                      (all user messages + latest returned tool batch).
``full_history``      All user messages + a *budgeted recent window* of returned
                      tool exchanges from the original request history: filled
                      newest-first (long call arguments and results head/tail
                      truncated) until the first exchange that does not fit, then
                      presented oldest-first; every older exchange is listed as
                      omitted. Not a full transcript once the budget is reached.
``static_shards``     All user messages + this expert's static Context Shard cards
                      (verbatim observation pointers with evidence refs; oldest
                      claims dropped first past ``max_lines_per_shard`` or the
                      character budget) + raw excerpts of its primary shard's most
                      recent evidence (newest-first until the budget is reached).

Both non-default views spend the same ``max_chars`` evidence budget. Every mode
carries the baseline packet's ``recent_completed_tool_exchanges`` verbatim, so no
expert is ever less informed about the current state than in the v0.10.0.1
baseline; the ledger refs of that batch are derived by matching those exchanges.
Evidence for the non-default views comes from the original request
(``raw_messages``), the canonical history the external harness sent.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence

from .ledger import EvidenceLedger, EvidenceUnit, LEDGER_VERSION, build_ledger, content_text
from .shards import DEFAULT_ACTOR_SHARDS, SHARD_VERSION, build_shards

VIEW_SCHEMA_VERSION = "expert_context_view.v2"
VIEW_MODES = ("candidate_packet", "full_history", "static_shards")
DEFAULT_VIEW_MODE = "candidate_packet"
CANDIDATE_ACTORS = ("D16", "D9")

DEFAULT_BUDGETS = {
    # Characters of JSON-serialized evidence *in addition to* the user requirements
    # and the verbatim latest batch, which every mode includes like the baseline.
    # Both non-default views get the same evidence budget (M2-C1 equal-budget rule);
    # max_result_chars also bounds each call's arguments. static_shards needs a
    # positive max_lines_per_shard; full_history has no shard lines (0).
    "full_history": {"max_chars": 24000, "max_result_chars": 4000, "max_lines_per_shard": 0},
    "static_shards": {"max_chars": 24000, "max_result_chars": 4000, "max_lines_per_shard": 40},
}

# Describes the packet layout inside the packet itself; the system prompt is fixed.
PACKET_FORMATS = {
    "full_history": (
        "user_requirements, then completed_tool_exchanges: a budgeted recent window of returned "
        "tool exchanges (call and observation) from the original request history, each with an "
        "evidence_ref. The window is filled from the newest exchange backwards until the length "
        "budget is reached and is shown oldest first; every older exchange is omitted and listed "
        "in omitted_exchange_refs. Long call arguments and results are head/tail truncated "
        "(truncated_exchange_refs). recent_completed_tool_exchanges is the latest returned batch "
        "in full."
    ),
    "static_shards": (
        "user_requirements; context_shards, each a task-local evidence shard assigned to you, "
        "whose claims are verbatim pointers to returned tool observations (status=observed) "
        "identified by evidence refs such as tool:<call id>; shard_evidence_excerpts, raw "
        "excerpts of the most recent evidence in your primary shard; and "
        "recent_completed_tool_exchanges, the latest returned batch in full. Error-signal "
        "flags and evidence_class labels are lexical hints, not verified failures or effects. "
        "Evidence outside your shards exists and is not shown here."
    ),
}


def normalize_mode(value: Any) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_VIEW_MODE
    mode = str(value).strip().lower().replace("-", "_")
    if mode not in VIEW_MODES:
        raise ValueError(f"unknown expert context view {value!r}; expected one of {VIEW_MODES}")
    return mode


def normalize_budgets(value: Any) -> dict[str, dict[str, int]]:
    merged = {mode: dict(spec) for mode, spec in DEFAULT_BUDGETS.items()}
    if value in (None, {}):
        return merged
    if not isinstance(value, Mapping):
        raise ValueError("candidate_context.budgets must be an object")
    for mode, spec in value.items():
        if mode not in merged or not isinstance(spec, Mapping):
            raise ValueError(f"unknown candidate_context budget {mode!r}")
        for key, number in spec.items():
            if key not in merged[mode] or type(number) is not int or number < 0:
                raise ValueError(f"invalid candidate_context budget {mode}.{key}")
            merged[mode][key] = number
    if merged["static_shards"]["max_lines_per_shard"] <= 0:
        # 0 would remove the only cap on shard claims.
        raise ValueError("invalid candidate_context budget static_shards.max_lines_per_shard: must be > 0")
    return merged


def _requirements(raw_messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"request_index": i, "message": deepcopy(m)}
            for i, m in enumerate(raw_messages) if isinstance(m, Mapping) and m.get("role") == "user"]


def _truncate_text(text: str, limit: int) -> tuple[str, bool]:
    if limit <= 0 or len(text) <= limit:
        return text, False
    head = int(limit * 0.67)
    tail = max(0, limit - head)
    omitted = len(text) - head - tail
    marker = f"\n[... {omitted} chars omitted by expert view; D12 keeps the full observation ...]\n"
    return text[:head] + marker + (text[-tail:] if tail else ""), True


def _truncate_call(call: Mapping[str, Any] | None, limit: int) -> tuple[Any, bool]:
    """Head/tail-truncate ``function.arguments`` like a result (same marker)."""
    call = deepcopy(call)
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict) or function.get("arguments") is None:
        return call, False
    raw = function["arguments"]
    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str)
    new_text, truncated = _truncate_text(text, limit)
    if truncated:
        function["arguments"] = new_text
    return call, truncated


def _exchange(unit: EvidenceUnit, max_result_chars: int) -> tuple[dict[str, Any], bool]:
    """Raw exchange with long call arguments and result content head/tail truncated."""
    result = deepcopy(unit.result) or {}
    text = content_text(result)
    new_text, truncated = _truncate_text(text, max_result_chars)
    if truncated:
        result["content"] = new_text
    call, call_truncated = _truncate_call(unit.call, max_result_chars)
    return {"evidence_ref": unit.ref, "history_index": unit.order,
            "call": call, "result": result}, truncated or call_truncated


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def _version(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


@dataclass
class ExpertViews:
    mode: str
    context_by_actor: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)  # private: contains evidence refs

    def public_summary(self) -> dict[str, Any]:
        """Content- and identifier-free summary for default traces/observer logs."""
        return {
            "schema_version": self.meta.get("schema_version"), "mode": self.mode,
            "view_version": self.meta.get("view_version"),
            "shard_version": self.meta.get("shard_version"),
            "ledger_tool_exchanges": self.meta.get("ledger", {}).get("tool_exchanges"),
            "ledger_requirements": self.meta.get("ledger", {}).get("requirements"),
            "ledger_error_signal_exchanges": self.meta.get("ledger", {}).get("error_signal_exchanges"),
            "actors": {actor: {
                "raw_ref_count": len(m.get("raw_refs", [])),
                "summarized_ref_count": len(m.get("summarized_refs", [])),
                "omitted_ref_count": len(m.get("omitted_refs", [])),
                "truncated_ref_count": len(m.get("truncated_refs", [])),
                "packet_chars": m.get("packet_chars"),
                "shard_ids": list(m.get("shard_ids", [])),
                "shard_versions": {s["shard_id"]: s["version"] for s in m.get("shards", [])},
            } for actor, m in self.meta.get("actors", {}).items()},
        }


def _full_history(ledger: EvidenceLedger, raw_messages, budget, latest_refs, recent):
    latest = set(latest_refs)
    older = [u for u in ledger.exchanges if u.ref not in latest]
    kept: list[dict[str, Any]] = []
    truncated_refs: list[str] = []
    used = 0
    for unit in reversed(older):  # newest first: a budgeted recent window
        exchange, truncated = _exchange(unit, budget["max_result_chars"])
        size = _size(exchange)
        if used + size > budget["max_chars"]:
            break  # everything older is omitted; never skip a newer exchange for an older one
        used += size
        kept.append(exchange)
        if truncated:
            truncated_refs.append(unit.ref)
    kept.reverse()
    kept_refs = [e["evidence_ref"] for e in kept]
    kept_set = set(kept_refs)
    omitted = [u.ref for u in older if u.ref not in kept_set]
    truncated_sorted = [r for r in kept_refs if r in set(truncated_refs)]
    packet = {
        "packet_format": PACKET_FORMATS["full_history"],
        "user_requirements": _requirements(raw_messages),
        "completed_tool_exchanges": kept,
        "recent_completed_tool_exchanges": recent,
        "omitted_exchange_refs": omitted,
        "truncated_exchange_refs": truncated_sorted,
        "scope": "All original requirements and a budgeted recent window of returned tool "
                 "exchanges from the original request history, oldest first within the window. "
                 "No D12 Memo, assistant plan, other expert opinion or inferred state. D12 retains "
                 "its full effective context. Do not infer that omitted work was not done or that "
                 "returned tools necessarily succeeded.",
    }
    meta = {"raw_refs": kept_refs + list(latest_refs), "summarized_refs": [], "omitted_refs": omitted,
            "truncated_refs": truncated_sorted, "shard_ids": [], "shards": [], "evidence_chars": used}
    return packet, meta


def _capped_card(packet: dict[str, Any], max_lines: int, remaining_chars: int) -> dict[str, Any]:
    """Keep requirement pointers and the newest observed claims within both caps.

    Oldest observed claims are dropped first: to at most ``max_lines`` claims in
    total, then until the card fits the remaining evidence budget. The card itself
    (scope, rule, requirement pointers) is always kept.
    """
    claims = packet["claims"]
    requirement_claims = [c for c in claims if c["status"] == "requirement"]
    observed = [c for c in claims if c["status"] != "requirement"]
    keep = len(observed)
    if max_lines and len(claims) > max_lines:
        keep = max(0, max_lines - len(requirement_claims))

    def build(count: int) -> dict[str, Any]:
        card = dict(packet)
        card["claims"] = requirement_claims + (observed[len(observed) - count:] if count else [])
        if count < len(observed):
            card["omitted_older_claims"] = len(observed) - count
        return card

    card = build(keep)
    while keep > 0 and _size(card) > remaining_chars:
        keep -= 1
        card = build(keep)
    return card


def _static_shards(ledger: EvidenceLedger, raw_messages, budget, actor, latest_refs, recent):
    cards = build_shards(ledger)
    owned = DEFAULT_ACTOR_SHARDS.get(actor, ("state_constraint",))
    latest = set(latest_refs)
    shard_packets = []
    summarized: list[str] = []
    omitted_lines: dict[str, int] = {}
    used = 0
    # Skeleton (scope, rule, requirement pointers) of each owned card, reserved up front
    # so a later card's skeleton never pushes the evidence past max_chars.
    skeletons = [_size(_capped_card(cards[t].as_packet(), budget["max_lines_per_shard"], 0)) for t in owned]
    for position, shard_type in enumerate(owned):
        card = cards[shard_type]
        packet = _capped_card(card.as_packet(), budget["max_lines_per_shard"],
                              budget["max_chars"] - used - sum(skeletons[position + 1:]))
        if "omitted_older_claims" in packet:
            omitted_lines[card.shard_id] = packet["omitted_older_claims"]
        used += _size(packet)
        shard_packets.append(packet)
        summarized.extend(c["ref"] for c in packet["claims"] if c["ref"].startswith("tool"))
    primary = cards[owned[0]]
    by_ref = ledger.by_ref
    excerpts: list[dict[str, Any]] = []
    truncated_refs: list[str] = []
    for ref in reversed(primary.evidence_refs):
        unit = by_ref.get(ref)
        if unit is None or unit.kind != "tool_exchange" or ref in latest:
            continue
        exchange, truncated = _exchange(unit, budget["max_result_chars"])
        size = _size(exchange)
        if used + size > budget["max_chars"]:
            break  # most recent first; an older excerpt never displaces a newer one
        used += size
        excerpts.append(exchange)
        if truncated:
            truncated_refs.append(ref)
    excerpts.sort(key=lambda e: e["history_index"])
    raw_refs = [e["evidence_ref"] for e in excerpts] + list(latest_refs)
    raw_set = set(raw_refs)
    shown = raw_set | set(summarized)
    packet = {
        "packet_format": PACKET_FORMATS["static_shards"],
        "user_requirements": _requirements(raw_messages),
        "context_shards": shard_packets,
        "shard_evidence_excerpts": excerpts,
        "recent_completed_tool_exchanges": recent,
        "scope": "Original requirements, this expert's task-local evidence shards (verbatim "
                 "observation pointers with evidence refs), raw excerpts of its primary shard, "
                 "and the latest returned tool batch in full. No D12 Memo, assistant plan, other "
                 "expert opinion or model-inferred state. D12 retains its full effective context. "
                 "Do not infer that omitted work was not done or that returned tools necessarily "
                 "succeeded.",
    }
    meta = {"raw_refs": raw_refs, "summarized_refs": [r for r in summarized if r not in raw_set],
            "omitted_refs": [u.ref for u in ledger.exchanges if u.ref not in shown],
            "truncated_refs": sorted(truncated_refs),
            "shard_ids": [cards[t].shard_id for t in owned],
            "shards": [cards[t].metadata() for t in owned],
            "omitted_older_claims": omitted_lines, "evidence_chars": used}
    return packet, meta


def build_expert_views(mode: Any, executor_messages: Sequence[Mapping[str, Any]],
                       raw_messages: Sequence[Mapping[str, Any]], *,
                       actors: Sequence[str] = CANDIDATE_ACTORS,
                       budgets: Mapping[str, Mapping[str, int]] | None = None,
                       baseline_packet=None) -> ExpertViews:
    """Return per-actor packets plus private metadata (evidence refs).

    ``baseline_packet`` is the original ``independent_packet``; in the default mode it
    is called exactly as before, so the expert request bytes do not change.
    """
    mode = normalize_mode(mode)
    if baseline_packet is None:
        from v0948_next.proposal_review import independent_packet as baseline_packet
    baseline = baseline_packet(executor_messages, raw_messages)
    views = ExpertViews(mode=mode)
    ledger = build_ledger(raw_messages, raw_messages)
    requirement_refs = [u.ref for u in ledger.requirements]
    # The ledger units that are the baseline packet's latest batch (content-matched,
    # so duplicate or missing call ids neither hide nor repeat an exchange).
    latest_refs = ledger.refs_for_exchanges(baseline.get("recent_completed_tool_exchanges"))
    merged = normalize_budgets(budgets)
    actor_meta: dict[str, Any] = {}
    for actor in actors:
        if mode == "candidate_packet":
            packet = baseline
            meta = {"raw_refs": list(latest_refs), "summarized_refs": [],
                    "omitted_refs": [u.ref for u in ledger.exchanges if u.ref not in set(latest_refs)],
                    "truncated_refs": [], "shard_ids": [], "shards": []}
        elif mode == "full_history":
            packet, meta = _full_history(ledger, raw_messages, merged["full_history"], latest_refs,
                                         deepcopy(baseline.get("recent_completed_tool_exchanges") or []))
        else:
            packet, meta = _static_shards(ledger, raw_messages, merged["static_shards"], actor, latest_refs,
                                          deepcopy(baseline.get("recent_completed_tool_exchanges") or []))
        meta["raw_refs"] = requirement_refs + meta["raw_refs"]
        meta["packet_chars"] = _size(packet)
        views.context_by_actor[actor] = packet
        actor_meta[actor] = meta
    views.meta = {
        "schema_version": VIEW_SCHEMA_VERSION, "mode": mode,
        "ledger": ledger.summary(), "ledger_version": LEDGER_VERSION,
        "shard_version": SHARD_VERSION if mode == "static_shards" else None,
        "budgets": merged.get(mode),
        "latest_batch_refs": list(latest_refs),
        "view_version": _version(mode, VIEW_SCHEMA_VERSION, LEDGER_VERSION,
                                 SHARD_VERSION if mode == "static_shards" else None, merged.get(mode)),
        "actors": actor_meta,
        "evidence_index": [u.metadata() for u in ledger.exchanges],
    }
    return views
