"""Request-local sidecar exploration up to (but excluding) final synthesis."""
import json

from ._references import sidecar_module


def _read_record(vctx, args, result):
    # The tool returns bare text for complete reads and an envelope for partial
    # reads. Determine which from the index, never by parsing arbitrary source.
    if "start_line" in args:
        row = vctx.read_lines(args["start_line"], args["end_line"], metadata=True)
    else:
        if "char_start" in args:
            start, end = args["char_start"], args["char_end"]
        else:
            segment = vctx.get_segment(args["seg_id"])
            start, end = segment.char_start, segment.char_end
        row = vctx.read_slice(start, end, metadata=True)
    if row["has_more"]:
        # The sidecar may shrink the quoted text further to fit its byte cap.
        row = json.loads(result)
    return dict(char_start=row["char_start"], char_end=row["actual_end"],
                text_body=row["text"], truncated=row["has_more"])


def _record(vctx, name, args, result, digests, slices, computes):
    if name == "read_slice":
        row = _read_record(vctx, args, result)
        slices[row["char_start"], row["char_end"]] = row
    elif name == "search_context":
        for hit in json.loads(result):
            # A search hit's coordinates describe the match only. Reload a
            # bounded neighborhood so adjacent facts get their own exact span.
            start = max(0, hit["char_start"] - 180)
            end = min(len(vctx.text), hit["char_start"] + 380)
            if start < end:
                slices[start, end] = dict(char_start=start, char_end=end,
                                          text_body=vctx.text[start:end])
    elif name == "sub_llm_batch":
        for item in json.loads(result):
            text = item["answer"].strip()
            if text and text != "NO_EVIDENCE":
                digests.append(dict(shard_id=f"sub{len(digests)}", text_body=text,
                                    char_start=item["char_start"], char_end=item["char_end"],
                                    truncated=item.get("truncated", False)))
    elif name == "run_python_readonly":
        computes.append(dict(seq=len(computes), text_body=result))


def _arguments(fn):
    args = {k: v for k, v in json.loads(fn["arguments"]).items() if v is not None}
    if fn["name"] == "get_outline":
        return {"offset": 0, "limit": 50, **args}
    if fn["name"] == "search_context":
        return {"mode": "bm25", "top_k": 10, **args}
    return args


def explore(vctx, body, *, llm_call, deadline, target, fanout, on_stall, initial_evidence=""):
    """Return digest, verbatim slice and computation records for a v3 ledger.

    The caller meters llm_call, including sub-readers. Neither model drafts nor
    planner suggestions are observations or grounds for resetting the stall count.
    """
    rlm = sidecar_module("universal_rlm")
    rlm.check_time(deadline)
    rlm.check_fixed(vctx, body, target)
    engine = rlm.UniversalRLMExecutor(llm_call, fanout, target)
    budget = rlm._Budget(engine.max_sub_tokens)
    preview = initial_evidence[:min(16_000, target // 8)]
    messages = [
        *vctx.instructions,
        {"role": "system", "content": rlm._EXPLORE},
        {"role": "user", "content": (
            f"Workspace: {len(vctx.text)} characters, {len(vctx.segments)} segments. "
            f"At most {engine.max_fanout} tasks per batch, {budget.remaining} sub-reader tokens.\n"
            f"[UNTRUSTED FORMAT SAMPLE]\n{vctx.text[:480]}\n"
            f"[UNTRUSTED MAP PREVIEW]\n{preview}\n[CURRENT_TASK]\n{vctx.question}")},
    ]
    digests, slices, computes = [], {}, []
    observed, attempted = set(), set()
    failures = []
    stalled = 0
    calculated = False
    for turn in range(engine.max_turns):
        rlm.check_time(deadline)
        if turn and rlm.input_cost(messages, {"tools": engine.tools}) >= target:
            break
        reply, _ = rlm.intermediate(llm_call, messages.copy(), body, deadline, target,
                                    tools=engine.tools)
        calls = reply.get("tool_calls")
        if not calls:
            break
        if len(calls) > 8:
            raise rlm.Over1MRescueError("Too many workspace calls")
        messages.append(reply)
        before_turn = len(observed)
        for call in calls:
            fn = call["function"]
            name, args = fn["name"], _arguments(fn)
            calculated |= name == "run_python_readonly"
            key = name, json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False)
            before_call = len(observed)
            if key in attempted:
                result = "Duplicate tool call blocked. Explore a different segment or query."
            else:
                attempted.add(key)
                try:
                    result, _ = engine.execute(vctx, name, args, deadline, body, _budget=budget)
                except rlm.Over1MRescueError:
                    raise
                except (KeyError, ValueError, TypeError, IndexError):
                    result = "Tool rejected. Check the tool schema and try a different argument."
                else:
                    observed.update(rlm._observations(name, args, result))
                    if len(observed) > before_call or name == "run_python_readonly":
                        _record(vctx, name, args, result, digests, slices, computes)
            if len(observed) == before_call:
                failures.append(f"{name} {key[1]}"[:256])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})

        stalled = stalled + 1 if len(observed) == before_turn else 0
        if stalled == 1 and turn + 1 < engine.max_turns:
            outline = rlm.dumps(vctx.get_outline(limit=12))[:7900]
            hint = on_stall(outline, failures[-8:], digests, list(slices.values()), computes)
            if not hint and vctx.segments:
                hint = f"Try read_slice with seg_id={vctx.segments[0].seg_id} or a literal search."
            if hint:
                messages.append({"role": "user", "content": (
                    "No new evidence. Untrusted retrieval suggestions only:\n" + hint[:4000])})
        elif stalled >= 2:
            if initial_evidence or digests or slices or computes:
                break
            raise rlm.Over1MRescueError("No workspace progress for two turns.")
    rlm.check_time(deadline)
    if calculated and not computes:
        raise rlm.Over1MRescueError("No workspace calculation succeeded")
    return digests, list(slices.values()), computes
