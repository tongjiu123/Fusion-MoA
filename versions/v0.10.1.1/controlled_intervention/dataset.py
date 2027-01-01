"""Offline B0 integrity checks and privacy-bounded, block-aware export.

This module neither trains a predictor nor estimates treatment effects. A block
is a paired unit, not four independent tasks; synthetic evidence is never
eligible for real-model training or causal analysis.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping
from uuid import UUID

from .contracts import Assignment, BlockPlan, BranchRecord


DISCLAIMER = (
    "Integrity-checked intervention records, not an effect estimate or trained "
    "model. Compare arms within frozen blocks; group all related snapshots and "
    "blocks by group_id when splitting. Synthetic results do not identify "
    "real-harness effects. Reported tokens may be incomplete subtotals; missing "
    "resources and missing rewards remain null. Shared memo cost is counted "
    "once per block, never as a measured per-arm expense."
)
INTEGER_RESOURCES = (
    "reported_completion_tokens", "reported_prompt_tokens", "reported_total_tokens",
    "calls_missing_usage", "model_calls_count",
)
WALL_RESOURCES = ("agent_wall_seconds", "verifier_wall_seconds", "gpu_seconds")
RESOURCE_FIELDS = INTEGER_RESOURCES + WALL_RESOURCES
TOKEN_RESOURCES = INTEGER_RESOURCES[:3]
MEMO_USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class DatasetValidationError(ValueError):
    """A safe error message that does not expose private captures or paths."""


def _json_uuid(value):
    if isinstance(value, UUID):
        return str(value)
    raise TypeError("non-JSON input")


def _validated(model, value, label):
    try:
        raw = value.model_dump(mode="python") if isinstance(value, model) else value
        # Revalidate mutable Pydantic instances and reject non-finite JSON even
        # in fields that are intentionally not part of the public export.
        # JSON-mode Pydantic dumping can silently turn NaN into None.
        json.dumps(raw, allow_nan=False, default=_json_uuid)
        return model.model_validate(raw)
    except (ValueError, TypeError, OverflowError):
        raise DatasetValidationError(f"invalid {label} envelope") from None


def _number(value, *, integer=False):
    if value is None:
        return None
    if (isinstance(value, bool) or not isinstance(value, int if integer else (int, float))
            or value < 0 or (isinstance(value, float) and not math.isfinite(value))):
        raise DatasetValidationError("resource measurement must be null or finite and nonnegative")
    return value


def _resources(record):
    raw = record.resources if record is not None else {}
    return {key: _number(raw.get(key), integer=key in INTEGER_RESOURCES)
            for key in RESOURCE_FIELDS}


def _missing_outcome(attempt_id):
    return {
        "outcome_id": None, "attempt_id": str(attempt_id), "source_ref": None,
        "source_kind": None, "official": False, "verifier_status": "missing",
        "score_status": "missing", "reward": None, "outcome": None,
        "agent_termination": "not_run", "elapsed_seconds": None,
    }


def _row(plan: BlockPlan, assignment: Assignment, record: BranchRecord | None):
    row = assignment.model_dump(mode="json")
    row.pop("schema_version")
    # The configuration reference is scoped to the frozen snapshot/block; no
    # private model endpoints, credentials, prompts, or config payloads escape.
    row["model_configuration_ref"] = {
        "configuration_id": row["configuration_id"],
        "snapshot_id": row["snapshot_id"], "block_id": row["block_id"],
    }
    row["treatment_bits"] = {actor: actor in assignment.members for actor in ("D16", "D9", "D13")}
    row["group_split_key"] = str(plan.protocol.group_id)
    row["domain"] = plan.protocol.domain
    row["result_status"] = "missing" if record is None else "recorded"
    row["evidence_type"] = "not_executed" if record is None else record.evidence_type
    row["environment_restored"] = record.environment_restored if record else False
    row["harness_resumed"] = record.harness_resumed if record else False
    row["intervention_consumed"] = record.intervention_consumed if record else False
    row["actual_dispatch"] = []
    row["expert_completion"] = []
    row["unknown_exposure_entries"] = 0
    for item in (record.dispatch if record else []):
        actor = item.get("actor")
        if actor is None:
            row["unknown_exposure_entries"] += 1
            continue
        if actor not in assignment.members:
            raise DatasetValidationError("target dispatch contains an unassigned expert")
        status = item.get("status_code")
        row["actual_dispatch"].append({"actor":actor, "status_code":status if type(status) is int and 100 <= status <= 599 else None})
    for item in (record.expert_completions if record else []):
        actor = item.get("actor")
        if actor is None:
            row["unknown_exposure_entries"] += 1
            continue
        if actor not in assignment.members:
            raise DatasetValidationError("target completion contains an unassigned expert")
        status = item.get("status")
        status = status if isinstance(status,str) and status in {"ok","empty","truncated","timeout","error"} else "unknown"
        row["expert_completion"].append({"actor":actor,"status":status,
            "completed_nonempty": status == "ok" and bool((item.get("content") or "").strip())
            if isinstance(item.get("content"), str) else None})
    # Free-form protocol errors may contain paths or model output. Only the
    # count and the eligibility exclusion are part of this learning export.
    row["protocol_error_count"] = len(record.protocol_errors) if record else 0
    row["outcome"] = (record.outcome.model_dump(mode="json", exclude={"schema_version"})
                      if record else _missing_outcome(assignment.attempt_id))
    row["resources"] = _resources(record)
    executed = bool(record and record.evidence_type == "executed_intervention"
                    and record.environment_restored and record.harness_resumed
                    and record.intervention_consumed and not record.protocol_errors)
    outcome = row["outcome"]
    scored = outcome["verifier_status"] == "completed" and outcome["score_status"] == "scored"
    official = scored and outcome["official"]
    # Agent censoring and official verification are independent: a timed-out
    # agent can leave an artifact which the official verifier successfully scores.
    success_label = executed and official
    resource_masks = {key: executed and value is not None
                      for key, value in row["resources"].items()}
    for key in TOKEN_RESOURCES:
        resource_masks[key] &= row["resources"]["calls_missing_usage"] == 0
    real = plan.protocol.domain == "real_harness"
    row["mask"] = {
        "executed_intervention": executed, "observed_score": scored,
        "official_score": official, "success_label": success_label,
        "cost": resource_masks,
    }
    row["eligible_for_real_model_training"] = real and success_label
    row["eligible_for_causal_analysis"] = real and success_label
    row["eligible_for_real_model_cost_training"] = {
        key: real and resource_masks[key] for key in RESOURCE_FIELDS
    }
    return row


def assemble_dataset(plan: BlockPlan, records: list[BranchRecord]) -> dict:
    """Validate every binding and retain every preregistered arm, including gaps.

    Input instances are revalidated because Pydantic model_copy and mutation
    otherwise permit bypassing the contract validators. Duplicate results are
    rejected, including byte-for-byte duplicates, rather than silently counted.
    """
    plan = _validated(BlockPlan, plan, "block plan")
    expected = {a.attempt_id: a for a in plan.assignments}
    by_attempt = {}
    outcome_ids = set()
    for raw_record in records:
        record = _validated(BranchRecord, raw_record, "branch result")
        attempt_id = record.assignment.attempt_id
        if attempt_id not in expected:
            raise DatasetValidationError("extra result: attempt is not preregistered in this block")
        if attempt_id in by_attempt:
            raise DatasetValidationError("duplicate or conflicting attempt result")
        if record.assignment != expected[attempt_id]:
            raise DatasetValidationError("result assignment differs from the frozen block assignment")
        if record.domain != plan.protocol.domain:
            raise DatasetValidationError("result domain differs from the frozen block protocol")
        if record.outcome.attempt_id != attempt_id:
            raise DatasetValidationError("outcome attempt does not match its branch assignment")
        if record.outcome.outcome_id in outcome_ids:
            raise DatasetValidationError("duplicate outcome identifier across attempts")
        outcome_ids.add(record.outcome.outcome_id)
        by_attempt[attempt_id] = record
    rows = [_row(plan, assignment, by_attempt.get(assignment.attempt_id))
            for assignment in sorted(plan.assignments, key=lambda a: a.order_index)]
    outcome_counts = Counter(row["outcome"]["outcome"] for row in rows)
    return {
        "schema_version": "fusion.intervention.dataset.v1", "disclaimer": DISCLAIMER,
        "group_id": str(plan.protocol.group_id), "group_split_key": str(plan.protocol.group_id),
        "snapshot_id": str(plan.snapshot_id), "block_id": str(plan.block_id),
        "configuration_id": str(plan.configuration_id), "domain": plan.protocol.domain,
        "independent_unit": "group_id", "paired_unit": "snapshot_id/block_id",
        "shared_memo_resources": {
            "memo_id": str(plan.memo.memo_id), "accounting_unit": "block",
            "count": 1, "source": plan.memo.source,
            "elapsed_seconds": plan.memo.elapsed_seconds,
            "usage": {key: _number(plan.memo.usage.get(key), integer=True)
                      for key in MEMO_USAGE_FIELDS},
        },
        "summary": {
            "preregistered_arms": len(rows), "recorded_arms": len(by_attempt),
            "missing_arms": len(rows) - len(by_attempt),
            "complete_block_coverage": len(rows) == len(by_attempt),
            "executed_intervention_arms": sum(row["mask"]["executed_intervention"] for row in rows),
            "official_scored_arms": sum(row["mask"]["official_score"] for row in rows),
            "success_labels": sum(row["mask"]["success_label"] for row in rows),
            "real_model_training_labels": sum(row["eligible_for_real_model_training"] for row in rows),
            "observed_passes": outcome_counts["pass"], "observed_failures": outcome_counts["fail"],
            "censored_arms": sum(row["outcome"]["agent_termination"] == "censored" for row in rows),
            "evidence_counts": dict(sorted(Counter(row["evidence_type"] for row in rows).items())),
        },
        "rows": rows,
    }


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DatasetValidationError("duplicate JSON key in input")
        result[key] = value
    return result


def _reject_constant(_value):
    raise DatasetValidationError("non-finite JSON number in input")


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
                          parse_constant=_reject_constant)
    except (OSError, UnicodeError, ValueError):
        raise DatasetValidationError("cannot read valid UTF-8 JSON input") from None


def export_block(block_dir: Path, output: Path) -> dict:
    """Read runner artifacts and write a new, privacy-bounded JSON dataset.

    Existing outputs are never overwritten. Results are discovered, not merely
    read from expected arms, so unexpected/duplicate attempts cannot disappear.
    """
    block_dir, output = Path(block_dir), Path(output)
    plan = _validated(BlockPlan, _read_json(block_dir / "block.json"), "block plan")
    records = []
    for path in sorted((block_dir / "branches").glob("*/result.json")):
        record = _validated(BranchRecord, _read_json(path), "branch result")
        if path.parent.name != str(record.assignment.attempt_id):
            raise DatasetValidationError("result directory does not match its attempt identifier")
        records.append(record)
    dataset = assemble_dataset(plan, records)
    # Exclusive creation protects private inputs as well as prior exports.
    with output.open("x", encoding="utf-8") as destination:
        json.dump(dataset, destination, indent=2, sort_keys=True, allow_nan=False)
        destination.write("\n")
    return dataset


def grouped_split(rows: list[dict], *, seed: int,
                  fractions: Mapping[str, float]) -> dict[str, list[dict]]:
    """Assign entire groups deterministically using caller-supplied proportions.

    Fractions are probabilities, not promises of exact counts in small samples.
    Hash assignment is stable to row ordering and adding unrelated groups.
    """
    names = ("train", "validation", "test")
    if (set(fractions) != set(names) or isinstance(seed, bool) or not isinstance(seed, int)
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0 for value in fractions.values())
            or not math.isclose(sum(fractions.values()), 1.0, rel_tol=0, abs_tol=1e-12)):
        raise DatasetValidationError("provide an integer seed and train/validation/test fractions summing to one")
    result: dict[str, list[dict]] = {name: [] for name in names}
    for row in rows:
        group = row.get("group_id")
        if not isinstance(group, str) or not group or row.get("group_split_key") != group:
            raise DatasetValidationError("rows must retain their group_id as group_split_key")
        fraction = int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8], "big") / 2**64
        cutoff = 0.0
        selected = names[-1]
        for name in names:
            cutoff += fractions[name]
            if fraction < cutoff:
                selected = name
                break
        result[selected].append(row)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        dataset = export_block(args.block, args.output)
    except (DatasetValidationError, OSError):
        parser.exit(2, "B0 export failed: invalid inputs or output is not a new writable file.\n")
    print(json.dumps(dataset["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
