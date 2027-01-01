"""Static, deterministic Context Shards over the Evidence Ledger (M2-C1 view).

A shard groups evidence by sub-task responsibility, not by token count, and the
same unit may appear in several shards (shared constraints are duplicated on
purpose). Shard "claims" are verbatim pointers to real observations
(status=observed); P0 adds no model-generated hypotheses, so no extra model
call or budget is introduced. Shard identity is the role, so a hot-swapped
expert can inherit it later. Routing uses the ledger's lexical action classes
(modify / verify = build, run or check / inspect / environment); they are hints
computed on the shell surface of a command, never verified effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Any

from .ledger import EvidenceLedger, EvidenceUnit

SHARD_VERSION = "static_shards.v2"

SHARD_TYPES = {
    "implementation": {
        "owner_role": "implementation_contribution",
        "subgoal": "deliver and verify the required change",
        "scope_note": "Returned tool exchanges that modified files/state or ran a build, run or "
                      "check command, and inspections of paths that were modified.",
    },
    "exploration": {
        "owner_role": "alternative_route",
        "subgoal": "find a route to the unresolved goal",
        "scope_note": "Inspections and environment probes, plus every exchange whose result "
                      "carries an error signal (attempted routes and tool errors).",
    },
    "state_constraint": {
        "owner_role": "state_and_constraints",
        "subgoal": "keep requirements, verified environment facts and current state",
        "scope_note": "All user requirements, environment probes, the latest build/run/check "
                      "result and the latest exchange touching each modified path.",
    },
}

# Which shards each read-only candidate expert owns in the static allocation.
DEFAULT_ACTOR_SHARDS = {
    "D16": ("implementation", "state_constraint"),
    "D9": ("exploration", "state_constraint"),
}


@dataclass
class ShardCard:
    shard_id: str
    shard_type: str
    owner_role: str
    subgoal: str
    evidence_refs: list[str] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    scope: str = "current_attempt"
    version: str = ""

    def as_packet(self) -> dict[str, Any]:
        return {"shard_id": self.shard_id, "scope": self.scope, "subgoal": self.subgoal,
                "owner_role": self.owner_role, "version": self.version,
                "selection_rule": SHARD_TYPES[self.shard_type]["scope_note"],
                "claims": self.observations}

    def metadata(self) -> dict[str, Any]:
        return {"shard_id": self.shard_id, "shard_type": self.shard_type, "version": self.version,
                "evidence_refs": list(self.evidence_refs)}


def _assign(ledger: EvidenceLedger) -> dict[str, list[EvidenceUnit]]:
    modified = set(ledger.modified_paths())
    groups: dict[str, list[EvidenceUnit]] = {key: [] for key in SHARD_TYPES}
    last_verify = None
    last_touch: dict[str, EvidenceUnit] = {}
    for unit in ledger.exchanges:
        classes = unit.action_classes
        touches_modified = bool(modified.intersection(unit.paths))
        if classes & {"modify", "verify"} or ("inspect" in classes and touches_modified):
            groups["implementation"].append(unit)
        if classes & {"inspect", "environment", "other"} and not classes & {"modify", "verify"}:
            if not touches_modified:
                groups["exploration"].append(unit)
        if unit.error_signal and unit not in groups["exploration"]:
            groups["exploration"].append(unit)
        if "environment" in classes:
            groups["state_constraint"].append(unit)
        if "verify" in classes:
            last_verify = unit
        for path in unit.paths:
            if path in modified:
                last_touch[path] = unit
    state = groups["state_constraint"]
    for unit in [last_verify, *last_touch.values()]:
        if unit is not None and unit not in state:
            state.append(unit)
    for key in groups:
        groups[key].sort(key=lambda u: u.order)
    return groups


def build_shards(ledger: EvidenceLedger) -> dict[str, ShardCard]:
    groups = _assign(ledger)
    cards: dict[str, ShardCard] = {}
    for shard_type, spec in SHARD_TYPES.items():
        units = list(groups[shard_type])
        observations = []
        if shard_type == "state_constraint":
            for req in ledger.requirements:
                observations.append({"ref": req.ref, "status": "requirement",
                                     "text": f"user requirement ({req.result_chars} chars), raw text in user_requirements"})
        for unit in units:
            observations.append({"ref": unit.ref, "status": "observed",
                                 "text": unit.observation_line(),
                                 "evidence_class": sorted(unit.action_classes)})
        refs = [o["ref"] for o in observations]
        digest = hashlib.sha256("\n".join([SHARD_VERSION, shard_type, *refs]).encode()).hexdigest()[:16]
        cards[shard_type] = ShardCard(
            shard_id=f"task-local-{shard_type}", shard_type=shard_type,
            owner_role=spec["owner_role"], subgoal=spec["subgoal"],
            evidence_refs=refs, observations=observations, version=digest)
    return cards
