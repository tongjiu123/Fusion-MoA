"""Produce a synthetic offline end-to-end research sidecar, never model/Harbor data."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from uuid import UUID

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collective_research.offline import export_dataset
from test_collective_observer import runtime_case, body_for, SCOPE


async def create(output):
    output.mkdir(parents=True, exist_ok=True)
    async with runtime_case() as case:
        # One attempt, two requests: one outcome must never become two labels.
        await case.complete(body_for("initial_panel", task_id="synthetic-task-a"))
        await case.complete(body_for("auto", task_id="synthetic-task-a"))
        second = {**SCOPE, "attempt_id": str(UUID(int=20))}
        await case.complete(body_for("auto", task_id="synthetic-task-b", scope=second))
        third = {**SCOPE, "attempt_id": str(UUID(int=30))}
        await case.complete(body_for("auto", task_id="synthetic-task-c", scope=third))
        await case.complete(body_for("auto", task_id="unreliable-scope", scope=None))
        events = case.events()
    feedback = [
        {"schema_version": "fusion.collective.feedback.v1", "feedback_id": str(UUID(int=100)),
         **SCOPE, "source_kind": "operator", "source_ref": str(UUID(int=101)),
         "score_status": "scored", "outcome": "pass", "reward": 1.0, "termination": "completed"},
        {"schema_version": "fusion.collective.feedback.v1", "feedback_id": str(UUID(int=200)),
         **second, "source_kind": "operator", "source_ref": str(UUID(int=201)),
         "score_status": "unscored", "outcome": None, "reward": None, "termination": "infra_error"},
    ]
    # These labels are deliberately synthetic operator examples, not official scores.
    for name, records in (("events.jsonl", events), ("feedback.synthetic.jsonl", feedback)):
        (output / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    report = export_dataset(output / "events.jsonl", output / "feedback.synthetic.jsonl",
                            output / "export", include_decisions=True)
    print(json.dumps({"synthetic_only": True, "requests": report["unique_requests"],
                      "attempts": report["unique_attempts"], "linked_feedback": report["linked_feedback"],
                      "request_only": report["request_only_requests"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(create(parser.parse_args().output))
