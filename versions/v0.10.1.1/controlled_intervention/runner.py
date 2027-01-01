"""External paired execution. No benchmark routing and no production On policy."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
from uuid import uuid4

import httpx

from collective_research.contracts import ACTIONS
from .contracts import Assignment, BlockPlan, BlockRegistration, BranchRecord, ExternalOutcome, ResumeProtocolError
from .session import IsolatedAuthorization, create_session, prepare_shared_memo
from .workspace import read_snapshot, restore_snapshot


def private_json(path, value):
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")


@asynccontextmanager
async def model_client(factory, domain):
    async with factory() as client:
        transports = [client._transport, *[t for t in client._mounts.values() if t is not None]]
        if domain == "synthetic":
            if any(not isinstance(t, httpx.MockTransport) for t in transports):
                raise PermissionError("synthetic execution must use offline MockTransport, never live model endpoints")
        elif any(isinstance(t, httpx.MockTransport) for t in transports):
            raise PermissionError("mock model transport must not be labeled real_harness evidence")
        yield client


def assignments(manifest, memo, block_id=None):
    protocol = manifest.protocol
    arms = list(protocol.arms)
    random.Random(protocol.seed).shuffle(arms)
    block_id = block_id or uuid4()
    return BlockPlan(schema_version="fusion.intervention.block.v1", block_id=block_id,
        snapshot_id=manifest.snapshot_id, configuration_id=manifest.configuration_id,
        protocol=protocol, memo=memo, assignments=[
            Assignment(schema_version="fusion.intervention.assignment.v1", assignment_id=uuid4(),
                snapshot_id=manifest.snapshot_id, configuration_id=manifest.configuration_id,
                protocol_id=protocol.protocol_id, block_id=block_id, run_id=protocol.run_id,
                group_id=protocol.group_id, trial_id=uuid4(), attempt_id=uuid4(), action=action,
                members=list(ACTIONS[action]), order_index=index, block_size=len(arms), seed=protocol.seed,
                randomization=protocol.randomization, randomization_unit="execution_slot_within_block",
                marginal_assignment_probability=1 / len(arms),
                conditional_assignment_probability=1 / (len(arms) - index), arm_inclusion_probability=1.0,
                memo_id=memo.memo_id, memo_condition=protocol.memo_condition,
                followup_policy=protocol.followup_policy)
            for index, action in enumerate(arms)])


async def _kill_owned(process):
    if process.returncode is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


async def external_verifier(branch_dir, protocol, assignment, termination):
    """The unchanged external verifier owns reward; never derive it from output text."""
    spec = protocol.verifier
    result_path = branch_dir / "verifier-result.json"
    source_ref = uuid4()
    raw = {}
    status = "not_run"
    started = time.monotonic()
    if result_path.exists():
        # Never accept an agent-created/stale score as fresh external feedback.
        outcome = ExternalOutcome(schema_version="fusion.intervention.outcome.v1", outcome_id=uuid4(),
            attempt_id=assignment.attempt_id, source_ref=source_ref, source_kind="external_verifier",
            official=bool(spec and spec.official), verifier_status="error", score_status="unscored",
            reward=None, outcome=None, agent_termination=termination, elapsed_seconds=0)
        private_json(branch_dir / "outcome.json", outcome.model_dump(mode="json"))
        return outcome
    if spec is not None:
        verifier_home = branch_dir / "verifier-home"
        verifier_home.mkdir(mode=0o700)
        (verifier_home / "tmp").mkdir(mode=0o700)
        environment = {key: os.environ[key] for key in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if key in os.environ}
        environment.update(FUSION_WORKSPACE=str(branch_dir / "workspace"),
                           FUSION_VERIFIER_RESULT=str(result_path), PYTHONIOENCODING="utf-8",
                           HOME=str(verifier_home), TMPDIR=str(verifier_home/"tmp"))
        # No model auth, assignment, reviewer, Memo or arm variables are exposed.
        with (branch_dir / "verifier.stdout").open("xb") as stdout, (branch_dir / "verifier.stderr").open("xb") as stderr:
            os.chmod(stdout.name, 0o600)
            os.chmod(stderr.name, 0o600)
            process = None
            try:
                process = await asyncio.create_subprocess_exec(*spec.command, cwd=branch_dir / "workspace",
                    env=environment, stdout=stdout, stderr=stderr, start_new_session=True)
                await asyncio.wait_for(process.wait(), timeout=protocol.verifier_seconds)
                status = "completed" if process.returncode == 0 else "error"
                if status == "completed":
                    if result_path.is_file():
                        raw = json.loads(result_path.read_text(encoding="utf-8"))
                        if not isinstance(raw, dict):
                            raise ValueError("verifier result must be an object")
                    else:
                        status = "missing"
            except asyncio.TimeoutError:
                status = "timeout"
            except asyncio.CancelledError:
                raise
            except (OSError, ValueError):
                status = "error"
            finally:
                if process is not None:
                    await _kill_owned(process)
    values = dict(schema_version="fusion.intervention.outcome.v1", outcome_id=uuid4(),
        attempt_id=assignment.attempt_id, source_ref=source_ref, source_kind="external_verifier",
        official=bool(spec and spec.official), verifier_status=status,
        score_status=("scored" if status == "completed" and raw.get("reward") is not None
                      else "missing" if status in {"missing", "not_run"} else "unscored"),
        reward=raw.get("reward") if status == "completed" else None,
        outcome=raw.get("outcome") if status == "completed" else None,
        agent_termination=termination, elapsed_seconds=time.monotonic() - started)
    try:
        outcome = ExternalOutcome(**values)
    except ValueError:
        outcome = ExternalOutcome(**{**values, "verifier_status":"error", "score_status":"unscored",
                                     "reward":None, "outcome":None})
    private_json(branch_dir / "outcome.json", outcome.model_dump(mode="json"))
    return outcome


def observed_resources(path):
    reports = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("event_type") == "resource_cost":
                reports.append(row["data"])
    calls = [call for report in reports for call in report.get("model_calls", [])]
    def subtotal(name):
        values = [report.get(name) for report in reports if report.get(name) is not None]
        return sum(values) if values else None
    return {"reported_prompt_tokens": subtotal("reported_prompt_tokens"),
            "reported_completion_tokens": subtotal("reported_completion_tokens"),
            "reported_total_tokens": subtotal("reported_total_tokens"),
            "calls_missing_usage": sum(r.get("calls_missing_usage", 0) for r in reports) if reports else None,
            "model_calls_count": len(calls) if reports else None, "model_calls": calls,
            "gpu_seconds": None, "observation_report_count": len(reports)}


def _missing_outcome(assignment, termination):
    return ExternalOutcome(schema_version="fusion.intervention.outcome.v1", outcome_id=uuid4(),
        attempt_id=assignment.attempt_id, source_ref=uuid4(), source_kind="external_verifier",
        official=False, verifier_status="not_run", score_status="missing", reward=None,
        outcome=None, agent_termination=termination)


async def run_block(snapshot_dir, output_dir, driver, client_factory, *, live_model_authorization=False):
    """Execute all preregistered arms once; never retry only the failures."""
    snapshot_dir, output_dir = Path(snapshot_dir).resolve(), Path(output_dir).resolve()
    source = read_snapshot(snapshot_dir)
    manifest, protocol = source["manifest"], source["manifest"].protocol
    if protocol.domain == "real_harness" and not live_model_authorization:
        raise PermissionError("real-model pilot requires separate explicit authorization")
    if driver.name != manifest.harness_adapter or driver.domain != protocol.domain:
        raise ValueError("registered harness adapter/domain must match captured protocol")
    if getattr(driver, "execution_kind", None) not in {"environment_resume", "information_injection"}:
        raise ValueError("adapter must declare its execution evidence boundary")
    if protocol.verifier is None:
        raise ValueError("pre-register an external verifier before assigning branches")
    if output_dir == snapshot_dir or output_dir.is_relative_to(snapshot_dir) or snapshot_dir.is_relative_to(output_dir):
        raise ValueError("block and snapshot directories must be disjoint")
    output_dir.mkdir(mode=0o700)  # Exclusive, no result overwrite or implicit resume.
    frozen = output_dir / "snapshot"
    shutil.copytree(snapshot_dir, frozen)
    source = read_snapshot(frozen)
    registration = BlockRegistration(schema_version="fusion.intervention.registration.v1",
        block_id=uuid4(), snapshot_id=manifest.snapshot_id, configuration_id=manifest.configuration_id,
        protocol=protocol, status="registered_before_memo")
    private_json(output_dir / "registration.json", registration.model_dump(mode="json"))
    private_json(output_dir / "driver.json", {"name":driver.name,"domain":driver.domain,
        "execution_kind":driver.execution_kind,
        "resume_command":list(getattr(driver,"resume_command",())),
        "qualification_ref":str(getattr(driver,"qualification_ref","not_applicable_synthetic"))})
    try:
        async with model_client(client_factory, protocol.domain) as client:
            memo = await prepare_shared_memo(source["configuration"], source["gateway_state"], source["request"],
                client, output_dir / "memo-trace.jsonl",
                source="synthetic_model_transport" if protocol.domain == "synthetic" else "measured_d12_generation")
    except BaseException as exc:
        private_json(output_dir / "preflight-failure.json", {"status":"no_branch_assigned",
                     "block_id":str(registration.block_id), "error_type":type(exc).__name__,
                     "reward":None, "cost":getattr(exc,"cost",None)})
        raise
    plan = assignments(manifest, memo, registration.block_id)
    private_json(output_dir / "block.json", plan.model_dump(mode="json"))
    (output_dir / "branches").mkdir(mode=0o700)
    authorization = IsolatedAuthorization.create()
    stop_requested = False
    for assignment in plan.assignments:
        branch_dir = output_dir / "branches" / str(assignment.attempt_id)
        restored = resumed = consumed = False
        errors, receipt, resources = [], {}, {}
        termination, evidence = "not_run", "not_executed"
        session = None
        agent_started = None
        observation_path = branch_dir / "observations.jsonl"
        try:
            if stop_requested:
                branch_dir.mkdir(mode=0o700)
            else:
                branch = restore_snapshot(frozen, branch_dir)
                restored = branch["restored"]
                private_json(branch_dir / "assignment.json", assignment.model_dump(mode="json"))
                async with model_client(client_factory, protocol.domain) as client:
                    session = create_session(authorization, assignment, memo, branch["configuration"],
                        branch["gateway_state"], branch["request"], client,
                        branch_dir / "gateway.jsonl", observation_path)
                    remaining = max(0.0, protocol.remaining_agent_seconds - memo.elapsed_seconds)
                    agent_started = time.monotonic()
                    try:
                        if remaining <= 0:
                            raise asyncio.TimeoutError
                        result = await asyncio.wait_for(driver.resume(branch, session, manifest), timeout=remaining)
                        if not isinstance(result, dict):
                            raise ResumeProtocolError("harness continuation must return a structured receipt")
                        resumed = result.get("harness_resumed") is True
                        if not resumed and driver.execution_kind == "environment_resume":
                            errors.append("native_harness_resume_not_confirmed")
                        if resumed:
                            confirmation = result.get("resume_receipt", result)
                            if (confirmation.get("snapshot_id") != str(manifest.snapshot_id)
                                    or confirmation.get("external_request_index") != protocol.decision.external_request_index
                                    or any(confirmation.get(key) is not True for key in
                                           ("resumed_from_checkpoint", "loop_executed", "side_effects_confined"))):
                                raise ResumeProtocolError("native harness receipt does not bind the checkpoint and actual loop")
                        termination = "completed"
                    except (asyncio.TimeoutError, TimeoutError):
                        termination = "censored"
                    except asyncio.CancelledError:
                        termination = "cancelled"
                        stop_requested = True
                    except Exception as exc:
                        termination = "infra_error"
                        resources["harness_error_type"] = type(exc).__name__
                        if isinstance(exc, ResumeProtocolError):
                            errors.append("harness_resume_protocol_violation")
                    finally:
                        receipt = session.receipt()
                        consumed = bool(receipt.get("consumed"))
                        # A qualified registered driver submitting the exact frozen
                        # next request has entered its continuation even if censored.
                        resumed = resumed or (consumed and driver.execution_kind == "environment_resume")
                        errors.extend(receipt.get("protocol_errors", []))
                        await session.aclose()
                        resources["agent_wall_seconds"] = time.monotonic() - agent_started
                        resources["remaining_agent_seconds_after_shared_memo"] = remaining
                if consumed and restored and not errors:
                    evidence = ("executed_intervention" if driver.execution_kind == "environment_resume" and resumed
                                else "information_injection")
                elif errors:
                    evidence = "invalid_execution"
        except asyncio.CancelledError:
            termination, stop_requested = "cancelled", True
        except Exception as exc:
            errors.append(type(exc).__name__)
            termination, evidence = "infra_error", "invalid_execution"
        branch_dir.mkdir(mode=0o700, exist_ok=True)
        try:
            resources.update(observed_resources(observation_path))
        except (OSError, ValueError):
            resources.update(reported_completion_tokens=None, reported_prompt_tokens=None,
                             reported_total_tokens=None, calls_missing_usage=None, model_calls_count=None,
                             observation_error="unreadable_or_incomplete", gpu_seconds=None)
        if restored and termination != "cancelled":
            try:
                outcome = await external_verifier(branch_dir, protocol, assignment, termination)
            except asyncio.CancelledError:
                stop_requested, termination = True, "cancelled"
                outcome = _missing_outcome(assignment, termination)
                private_json(branch_dir / "outcome.json", outcome.model_dump(mode="json"))
        else:
            outcome = _missing_outcome(assignment, termination)
            private_json(branch_dir / "outcome.json", outcome.model_dump(mode="json"))
        resources["verifier_wall_seconds"] = outcome.elapsed_seconds
        record = BranchRecord(schema_version="fusion.intervention.branch.v1", assignment=assignment,
            domain=protocol.domain, evidence_type=evidence, environment_restored=restored,
            harness_resumed=resumed, intervention_consumed=consumed,
            dispatch=receipt.get("dispatch", []), expert_completions=receipt.get("candidates", []),
            outcome=outcome, resources=resources, protocol_errors=errors)
        private_json(branch_dir / "result.json", record.model_dump(mode="json"))
    if stop_requested:
        raise asyncio.CancelledError
    return plan
