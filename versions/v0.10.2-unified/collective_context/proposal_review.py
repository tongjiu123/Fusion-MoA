"""Independent candidate baseline from v0.10.1.1 for the native context views."""

from copy import deepcopy


def independent_packet(executor_messages, raw_messages):
    """Original requirements and latest completed tool batch; no generated Memo.

    No new summarizer or semantic state inference. Include all user updates so
    an intermediate constraint is not silently lost. Keep tool arguments only
    with returned observations, never assistant prose or unexecuted proposals.
    """
    requirements = [
        {"request_index": i, "message": deepcopy(m)}
        for i, m in enumerate(raw_messages) if m.get("role") == "user"
    ]
    latest = next((i for i in range(len(executor_messages) - 1, -1, -1)
                   if executor_messages[i].get("role") == "tool"), None)
    exchanges = []
    if latest is not None:
        result = executor_messages[latest]
        owner = next((i for i in range(latest - 1, -1, -1)
                      if executor_messages[i].get("role") == "assistant"
                      and any(c.get("id") == result.get("tool_call_id")
                              for c in executor_messages[i].get("tool_calls") or [])), None)
        if owner is None:
            exchanges = [{"context_index": latest, "call": None, "result": deepcopy(result)}]
        else:
            calls = {c["id"]: c for c in executor_messages[owner].get("tool_calls") or []}
            exchanges = [
                {"context_index": i, "call": deepcopy(calls[m["tool_call_id"]]),
                 "result": deepcopy(m)}
                for i, m in enumerate(executor_messages[owner + 1:latest + 1], owner + 1)
                if m.get("role") == "tool" and m.get("tool_call_id") in calls
            ]
    return {
        "user_requirements": requirements,
        "recent_completed_tool_exchanges": exchanges,
        "scope": "Selected original requirements and latest returned tool batch only. "
                 "No D12 Memo, assistant plan, other expert opinion or inferred state. "
                 "Earlier observations and any Compact are not reconstructed here. "
                 "D12 retains its full effective context. Do not infer that omitted "
                 "work was not done or that returned tools necessarily succeeded.",
    }
