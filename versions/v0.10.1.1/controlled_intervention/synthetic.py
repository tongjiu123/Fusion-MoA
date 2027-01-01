"""CPU-only executed branching fixture. Never measures LLM competence."""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4, uuid5, NAMESPACE_URL

import httpx

from v0948_next.gateway_integration import GenericMOAOrchestrator, ModelEndpoint
from v0948_next.task_identity import resolve_task_identity
from .contracts import DecisionPoint, ExperimentProtocol, ResourceInventory, VerifierSpec, ResumeProtocolError
from .runner import run_block, private_json
from .session import export_configuration, export_task_state
from .workspace import capture_snapshot


TOOLS = [{"type":"function", "function":{"name":"write_total", "description":"Update only the registered local total file and SQLite row.",
    "parameters":{"type":"object", "properties":{}, "additionalProperties":False}}}]


def envelope(model, content, finish="stop", calls=None):
    message = {"role":"assistant", "content":content}
    if calls is not None:
        message["tool_calls"] = calls
    return {"id":"synthetic-model-response", "object":"chat.completion", "model":model,
            "choices":[{"index":0,"message":message,"finish_reason":finish}],
            "usage":{"prompt_tokens":120,"completion_tokens":12,"total_tokens":132}}


class SyntheticModels:
    def __init__(self, *, memo_failure=False):
        self.requests = []
        self.memo_failure = memo_failure

    async def post(self, request):
        body = json.loads(request.content)
        self.requests.append(deepcopy(body))
        actor = body["model"]
        system = body["messages"][0].get("content", "")
        if actor != "D12":
            text = {"D16":"NO_CHANGE", "D9":"NO_ALTERNATIVE", "D13":"STATE_OK"}[actor]
            return httpx.Response(200, json=envelope(actor, text))
        if "Current Action Memo" in system:
            return httpx.Response(200, json=envelope(actor,
                "NEXT ACTION: write total. VERIFIED STATE: input was read. UNRESOLVED: persist result.",
                "length" if self.memo_failure else "stop"))
        finished = any(m.get("role") == "tool" and m.get("name") == "write_total" for m in body["messages"])
        if finished:
            return httpx.Response(200, json=envelope(actor, "Completed."))
        return httpx.Response(200, json=envelope(actor, None, "tool_calls", [{
            "id":"synthetic-write", "type":"function", "function":{"name":"write_total", "arguments":"{}"}}]))

    def client(self):
        return httpx.AsyncClient(transport=httpx.MockTransport(self.post))


class SyntheticHarness:
    name = "synthetic_native_file_sqlite_v1"
    domain = "synthetic"
    execution_kind = "environment_resume"

    def __init__(self, fault="none"):
        self.fault = fault
        if fault == "replay_only":
            self.execution_kind = "information_injection"

    async def resume(self, branch, session, manifest):
        native_path = branch["harness_state"] / "cursor.json"
        state = json.loads(native_path.read_text())
        if (state["next_request"] != manifest.protocol.decision.external_request_index
                or state["completed_tools"] != 1 or state["status"] != "paused_before_model"
                or state.get("fixture_fault") != self.fault):
            raise ResumeProtocolError("native checkpoint does not match pre-registered request boundary")
        request = deepcopy(branch["request"])
        response = await session.complete(request)
        if self.fault == "replay_only":
            return {"harness_resumed":False, "model_response_only":True}
        if self.fault == "harness_error":
            raise RuntimeError("synthetic infrastructure failure after assignment")
        if response.status_code != 200:
            raise RuntimeError("model transport failed")
        message = response.payload["choices"][0]["message"]
        calls = message.get("tool_calls", [])
        if len(calls) != 1 or calls[0]["function"]["name"] != "write_total" or json.loads(calls[0]["function"]["arguments"]) != {}:
            raise ValueError("fixture tool permissions are fixed and file-scoped")
        # This is actual tool execution in the independent restored workspace.
        workspace = branch["workspace"]
        total = sum(json.loads((workspace / "numbers.json").read_text()))
        (workspace / "total.txt").write_text(str(total), encoding="utf-8")
        with closing(sqlite3.connect(workspace / "state.sqlite")) as db, db:
            db.execute("INSERT OR REPLACE INTO result(id,total) VALUES(1,?)", (total,))
        state.update(completed_tools=2, next_request=state["next_request"] + 1, status="after_tool")
        native_path.write_text(json.dumps(state), encoding="utf-8")
        if self.fault == "agent_timeout":
            await asyncio.Event().wait()
        request["messages"].extend([message, {"role":"tool", "tool_call_id":calls[0]["id"],
                                    "name":"write_total", "content":"total persisted"}])
        final = await session.complete(request)
        if final.status_code != 200 or final.payload["choices"][0]["finish_reason"] != "stop":
            raise RuntimeError("fixture continuation did not terminate normally")
        state["status"] = "completed"
        native_path.write_text(json.dumps(state), encoding="utf-8")
        return {"harness_resumed":True, "snapshot_id":str(manifest.snapshot_id),
                "resumed_from_checkpoint":True,
                "external_request_index":manifest.protocol.decision.external_request_index,
                "loop_executed":True, "side_effects_confined":True}


async def create_fixture(root, *, seed=19, fault="none"):
    root = Path(root).resolve()
    root.mkdir(mode=0o700)
    workspace, native = root / "source-workspace", root / "source-native"
    workspace.mkdir(mode=0o700)
    native.mkdir(mode=0o700)
    (workspace / "numbers.json").write_text("[4, -2, 9]", encoding="utf-8")
    (workspace / "prefix.txt").write_text("completed_before_checkpoint", encoding="utf-8")
    with closing(sqlite3.connect(workspace / "state.sqlite")) as db, db:
        db.execute("CREATE TABLE prefix(id INTEGER PRIMARY KEY,value TEXT)")
        db.execute("INSERT INTO prefix VALUES(1,'completed_before_checkpoint')")
        db.execute("CREATE TABLE result(id INTEGER PRIMARY KEY,total INTEGER)")
    if fault == "verifier_timeout":
        (workspace / "slow_verifier").write_text("fixture", encoding="utf-8")
    private_json(native / "cursor.json", {"next_request":2, "completed_tools":1, "status":"paused_before_model", "fixture_fault":fault})
    request = {"model":"fusion-moa-v01001-general", "stream":False, "temperature":0.6,
        "max_tokens":16384, "chat_template_kwargs":{"enable_thinking":True,"reasoning_effort":"medium"},
        "messages":[{"role":"system","content":"Continue completed work using the supplied file-scoped tool."},
                    {"role":"user","content":"Persist the total of the already read numbers to the file and database; retain prefix state."},
                    {"role":"assistant","content":None,"tool_calls":[{"id":"prior-read","type":"function","function":{"name":"read_numbers","arguments":"{}"}}]},
                    {"role":"tool","tool_call_id":"prior-read","name":"read_numbers","content":(workspace/"numbers.json").read_text()}],
        "tools":TOOLS, "metadata":{"task_id":str(uuid4()),"moa":{"mode":"initial_panel"}}}
    models = SyntheticModels(memo_failure=fault == "memo_failure")
    profiles = json.loads((Path(__file__).resolve().parents[1] / "proposal_review_profiles.json").read_text())
    async with models.client() as client:
        orch = GenericMOAOrchestrator(executor=ModelEndpoint("D12","https://offline.invalid/D12/v1"),
            analysts={a:ModelEndpoint(a,f"https://offline.invalid/{a}/v1") for a in ("D16","D9","D13")},
            run_id="synthetic-prior",trace_path=root/"prefix-trace.jsonl",client=client,
            panel_strategy="proposal_review",proposal_review_profiles=profiles,
            analyst_deadline_seconds=120,analyst_max_tokens=768,executor_max_tokens=16384,
            executor_timeout_seconds=6900,output_recovery_max_tokens=512,coordination_mode="shadow")
        configuration = export_configuration(orch)
        gateway_state = export_task_state(orch, resolve_task_identity(request["messages"],request["metadata"]))
        await orch.aclose()
    protocol = ExperimentProtocol(schema_version="fusion.intervention.protocol.v1",protocol_id=uuid4(),
        run_id=uuid4(),group_id=uuid5(NAMESPACE_URL,"fusion-synthetic-file-sqlite-v1"),decision=DecisionPoint(registration_id=uuid4(),external_request_index=2,
            selected_before_outcome=True,pending_tool_operations=0,native_harness_checkpoint=True),
        randomization="complete_block_random_permutation",seed=seed,
        remaining_agent_seconds=0.2 if fault == "agent_timeout" else 30,
        verifier_seconds=0.1 if fault == "verifier_timeout" else 10,
        memo_condition="shared_precomputed",followup_policy="inherited_auto",domain="synthetic",
        authorized_isolated_research=True,verifier=VerifierSpec(
            command=[sys.executable,str(Path(__file__).with_name("fixture_verifier.py"))],official=False))
    capture_snapshot(root/"snapshot", workspace, native, request,gateway_state,configuration,protocol,
        ResourceInventory(declared_complete=True,quiescent=True,isolation="trusted_local_file_tools",sqlite_files=["state.sqlite"]),
        environment_id="synthetic-python-sqlite-quiescent-v1",harness_adapter=SyntheticHarness.name)
    return root / "snapshot", models


async def demo(output, seed=19, fault="none"):
    from .dataset import export_block
    snapshot, models = await create_fixture(output,seed=seed,fault=fault)
    plan = await run_block(snapshot, Path(output)/"block",SyntheticHarness(fault),models.client)
    export = export_block(Path(output)/"block",Path(output)/"dataset.json")
    print(json.dumps({"synthetic_only":True,"block_id":str(plan.block_id),"branches":len(plan.assignments),
                      "model_transport_calls":len(models.requests),"output":str(output)}))
    return export


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--seed",default=19,type=int)
    parser.add_argument("--fault",choices=("none","agent_timeout","harness_error","verifier_timeout","replay_only","memo_failure"),default="none")
    args = parser.parse_args()
    asyncio.run(demo(args.output,args.seed,args.fault))
