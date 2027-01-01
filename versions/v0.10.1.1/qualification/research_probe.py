"""CPU-stub qualification of an external, Bash-only checkpoint research loop.

Consumes an actual native-probe capture, not a reconstructed task prompt. This
does NOT resume Claude's process or qualify stock Claude checkpoint recovery.
The original Verifier may score the resulting files, but these records are
neither Claude/Harbor Agent results nor real-LLM intervention training evidence.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time
from urllib.request import urlopen
from uuid import uuid4

import httpx

from collective_research.contracts import ACTIONS
from controlled_intervention.contracts import Assignment, FOUR_ARMS
from controlled_intervention.runner import observed_resources
from controlled_intervention.session import IsolatedAuthorization, create_session, prepare_shared_memo
from qualification.docker_sandbox import OwnedDocker
from qualification.native_probe import inspect_files, port, process, save
from qualification.official_verifier import run_official_verifier


DOMAIN = "real_environment_stub_qualification"
MAX_REQUESTS = 3  # Predeclared CPU qualification bound, NOT the GPU Pilot budget.
SEED = 19


def stub_configuration(configuration, stub_port):
    """Change only transport addresses; never inherit production credentials."""
    if type(stub_port) is not int or not 0 < stub_port < 65536:
        raise ValueError("invalid loopback stub port")
    result = deepcopy(configuration)
    for actor, endpoint in [("D12", result["executor"]), *result["analysts"].items()]:
        endpoint["base_url"] = f"http://127.0.0.1:{stub_port}/stub/{actor}/v1"
        if endpoint.get("api_key"):
            # Credentials must never be inherited by this CPU-only program.
            raise ValueError("qualification capture unexpectedly contains model credentials")
    return result


def register(capture):
    arms = list(FOUR_ARMS)
    random.Random(SEED).shuffle(arms)
    return {"schema_version": "fusion.b1.research_qualification.v1",
        "domain": DOMAIN, "real_llm": False, "training_eligible": False,
        "claude_native_resume": False, "harbor_agent_result": False,
        "capture": str(capture), "task": "sanitize-git-repo",
        "external_request_index": 2, "max_model_requests_per_branch": MAX_REQUESTS,
        "bound_scope": "CPU protocol qualification only; not original Agent task time limit",
        "arms": list(FOUR_ARMS), "order": arms, "seed": SEED,
        "randomization": "complete_block_random_permutation",
        "memo_condition": "shared_precomputed", "followup_policy": "inherited_auto",
        **{key: str(uuid4()) for key in ("run_id", "group_id", "snapshot_id",
            "configuration_id", "protocol_id", "block_id")}}


def assign(registration, memo):
    return [Assignment(schema_version="fusion.intervention.assignment.v1",
        assignment_id=uuid4(), trial_id=uuid4(), attempt_id=uuid4(),
        **{key: registration[key] for key in ("snapshot_id", "configuration_id",
            "protocol_id", "block_id", "run_id", "group_id")},
        action=action, members=list(ACTIONS[action]), order_index=index,
        block_size=4, seed=SEED, randomization="complete_block_random_permutation",
        randomization_unit="execution_slot_within_block", marginal_assignment_probability=.25,
        conditional_assignment_probability=1 / (4-index), arm_inclusion_probability=1.0,
        memo_id=memo.memo_id, memo_condition="shared_precomputed", followup_policy="inherited_auto")
        for index, action in enumerate(registration["order"])]


def mechanism_checks(summary):
    """Protocol checks, deliberately independent of the original Verifier score."""
    receipt = summary.get("receipt", {})
    expected = summary["assignment"]["members"]
    return {
        "external_tool_loop_completed": summary.get("termination") == "completed",
        "target_consumed_once": receipt.get("consumed") is True and receipt.get("request_index") == 1,
        "assigned_dispatch_exact": sorted(item["actor"] for item in receipt.get("dispatch", [])) == sorted(expected),
        "completed_experts_exact": sorted(item["actor"] for item in receipt.get("candidates", [])
            if item.get("status") == "ok" and item.get("content", "").strip()) == sorted(expected),
        "protocol_errors_absent": receipt.get("protocol_errors") == [],
        "prefix_not_replayed": summary.get("prefix_count") == "1",
        "pending_tool_once": summary.get("suffix_count") == "1",
        "branch_isolation": summary.get("unrun_siblings_unchanged") is True,
    }


async def continue_branch(session, request, docker, container, output):
    """Execute Bash externally and preserve all messages/tools/parameters.

    Unsupported native tools stop qualification; they are not silently replaced
    with Bash or claimed to behave like Claude Code. No already-completed prefix
    operation is replayed by this runner.
    """
    body = deepcopy(request)
    completed_ids = {m.get("tool_call_id") for m in body["messages"] if m.get("role") == "tool"}
    for step in range(1, MAX_REQUESTS + 1):
        save(output / f"request-{step:02d}.json", body)
        result = await session.complete(body)
        save(output / f"response-{step:02d}.json", result.payload)
        if result.status_code != 200:
            raise RuntimeError(f"model HTTP status {result.status_code}")
        choice = result.payload["choices"][0]
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if not calls:
            return {"termination": "completed" if choice["finish_reason"] == "stop" else "censored",
                    "finish_reason": choice["finish_reason"], "model_requests": step}
        if choice["finish_reason"] != "tool_calls":
            raise ValueError("incomplete/non-native tool generation cannot be executed")
        # Validate the entire turn before executing any tool in it.
        pending = []
        for call in calls:
            function = call["function"]
            if call.get("type") != "function" or function.get("name") != "Bash":
                raise ValueError("research qualification supports only native Bash")
            identifier = call["id"]
            if not isinstance(identifier, str) or not identifier or identifier in completed_ids:
                raise ValueError("duplicate/invalid tool-call identity; refusing side-effect replay")
            arguments = json.loads(function["arguments"])
            command = arguments.get("command")
            if not isinstance(command, str) or not command.strip() or arguments.get("run_in_background"):
                raise ValueError("qualification requires synchronous nonempty Bash command")
            timeout_ms = arguments.get("timeout", 60000)
            if type(timeout_ms) not in (int, float) or not 0 < timeout_ms <= 60000:
                raise ValueError("Bash timeout exceeds predeclared CPU qualification scope")
            completed_ids.add(identifier)
            pending.append((identifier, command, timeout_ms / 1000))
        body["messages"].append(deepcopy(message))
        for index, (identifier, command, timeout) in enumerate(pending):
            started = time.monotonic()
            result = await asyncio.to_thread(docker.exec, container,
                                            ["bash", "-c", command], timeout=timeout)
            tool = {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
            save(output / f"tool-{step:02d}-{index:02d}.json",
                 {"tool_call_id": identifier, **tool, "wall_seconds": time.monotonic()-started})
            body["messages"].append({"role": "tool", "tool_call_id": identifier,
                                     "content": json.dumps(tool, ensure_ascii=False)})
    return {"termination": "censored", "finish_reason": None,
            "model_requests": MAX_REQUESTS, "reason": "qualification_request_bound"}


@contextmanager
def cpu_stub(root, runtime, output):
    stub_port = port()
    environment = {key: value for key, value in os.environ.items() if key in ("PATH", "LANG", "HOME")}
    environment["PYTHONPATH"] = str(root)
    command = [runtime / "venv-gateway/bin/python", "-m", "qualification.stub_gateway",
               "--output", output / "wire", "--port", stub_port, "--no-gate"]
    with process(command, output / "stub.log", environment) as child:
        deadline = time.monotonic() + 30
        while True:
            try:
                with urlopen(f"http://127.0.0.1:{stub_port}/health", timeout=1) as response:
                    if response.status == 200:
                        break
            except OSError:
                if child.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("CPU stub failed to start; see stub.log")
                time.sleep(.2)
        yield stub_port


async def run(capture, output, runtime, task):
    capture, output, runtime, task = map(Path, (capture, output, runtime, task))
    prefix = capture / "prefix"
    source = {"configuration": json.loads((prefix / "wire/configuration.json").read_text()),
              "gateway_state": json.loads((prefix / "wire/gateway-002-state-before.json").read_text()),
              "request": json.loads((prefix / "wire/gateway-002-effective.json").read_text()),
              "filesystem": json.loads((prefix / "filesystem.json").read_text()),
              "snapshot": json.loads((capture / "snapshot.json").read_text())}
    boundary = json.loads((prefix / "wire/boundary.json").read_text())
    if boundary.get("external_request_index") != 2 or not boundary.get("received_before_orchestrator_dispatch"):
        raise ValueError("requires the registered second request before Gateway dispatch")
    if (source["filesystem"].get("/tmp/fusion-b1-prefix", {}).get("content") != "1"
            or "/tmp/fusion-b1-suffix" in source["filesystem"]):
        raise ValueError("capture does not precede the single pending suffix operation")
    if not (task / "tests/test.sh").is_file():
        raise ValueError("original task tests/test.sh required")
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    registration = register(capture)
    save(output / "registration.json", registration)  # Before model or Verifier output.
    for name, data in source.items():
        save(output / f"captured-{name}.json", data)
    docker = OwnedDocker(source["snapshot"]["run_id"])
    containers, summaries = [], []
    try:
        for index in range(4):
            container = docker.restore(source["snapshot"], f"research-{registration['run_id'][:8]}-{index}")
            containers.append(container)
            state = inspect_files(docker, container)
            save(output / f"filesystem-before-{index}.json", state)
            if state != source["filesystem"]:
                raise ValueError("restored branch filesystem differs from native boundary")
        with cpu_stub(Path(__file__).resolve().parents[1], runtime, output) as stub_port:
            configuration = stub_configuration(source["configuration"], stub_port)
            save(output / "configuration.json", configuration)
            async with httpx.AsyncClient(trust_env=False) as client:
                memo = await prepare_shared_memo(configuration, source["gateway_state"], source["request"],
                    client, output / "shared-memo-trace.jsonl", source="synthetic_model_transport")
            save(output / "shared-memo.json", memo.model_dump(mode="json"))
            plan = assign(registration, memo)
            save(output / "assignments.json", [item.model_dump(mode="json") for item in plan])
            for assignment, container in zip(plan, containers):
                directory = output / assignment.action
                directory.mkdir(mode=0o700)
                started = time.monotonic()
                session = None
                summary = {"domain": DOMAIN, "real_llm": False, "training_eligible": False,
                    "claude_native_resume": False, "harbor_agent_result": False,
                    "assignment": assignment.model_dump(mode="json"), "container_id": container}
                async with httpx.AsyncClient(trust_env=False) as client:
                    try:
                        session = create_session(IsolatedAuthorization.create(), assignment, memo,
                            configuration, source["gateway_state"], source["request"], client,
                            directory / "gateway-trace.jsonl", directory / "observations.jsonl")
                        summary.update(await continue_branch(session, source["request"], docker, container, directory))
                    except Exception as error:
                        summary.update(termination="infra_error", error_type=type(error).__name__, detail=str(error))
                    finally:
                        if session is not None:
                            summary["receipt"] = session.receipt()
                            await session.aclose()
                summary["agent_wall_seconds"] = time.monotonic()-started
                summary["resources"] = observed_resources(directory / "observations.jsonl")
                after = inspect_files(docker, container)
                save(directory / "filesystem-after.json", after)
                summary["prefix_count"] = after.get("/tmp/fusion-b1-prefix", {}).get("content")
                summary["suffix_count"] = after.get("/tmp/fusion-b1-suffix", {}).get("content")
                # Suffix changes must not have reached any not-yet-run clone.
                summary["unrun_siblings_unchanged"] = all(
                    inspect_files(docker, other) == source["filesystem"]
                    for other in containers[assignment.order_index+1:])
                summary["mechanism_checks"] = mechanism_checks(summary)
                summary["mechanism_qualified"] = all(summary["mechanism_checks"].values())
                if summary["termination"] == "completed":
                    summary["official_verifier"] = await asyncio.to_thread(
                        run_official_verifier, docker, container, task, directory / "verifier", 900,
                        dependencies=runtime / "verifier-deps")
                else:
                    summary["official_verifier"] = {"status": "not_run", "reward": None,
                                                      "reason": "qualification_did_not_complete"}
                save(directory / "result.json", summary)
                summaries.append(summary)
            save(output / "summary.json", {"domain": DOMAIN, "real_llm": False,
                "training_eligible": False, "claude_native_resume": False, "harbor_agent_result": False,
                "mechanism_qualified": len(summaries) == 4 and all(row["mechanism_qualified"] for row in summaries),
                "physical_memo_calls": 1, "shared_memo_cost": {
                    "wall_seconds": memo.elapsed_seconds, "usage": memo.usage},
                "online_cost_convention": "each independent online attempt owes one full Memo call; no divide-by-four",
                "online_cost_estimate": None, "branches": summaries})
    finally:
        for container in containers:
            docker.cleanup(container)  # Never remove other containers sharing the capture owner.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "output", "runtime", "task"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.capture, args.output, args.runtime, args.task))


if __name__ == "__main__":
    main()
