"""Offline checks for the descriptive M2-C1 analysis tool (collective_context.analysis).

    .venv/bin/python -m unittest discover -s tests -p test_collective_context_analysis.py -v

Every attempt directory here is synthetic and written to a temporary directory;
packets come from the real view builders so their shapes match the capture. The
assertions avoid hard-coding view internals (budgets/shard routing belong to
collective_context.views and may change independently).
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collective_context import VIEW_MODES, build_expert_views  # noqa: E402
from collective_context import analysis as A  # noqa: E402
from v0948_next.proposal_review import independent_packet, review_guidance, review_packet  # noqa: E402

TRACE = "fusion-moa-v0944-trace-v1"
JOB_SCHEMA = "fusion.v01011.m2c1.job.v1"
AGENT_SECONDS = 900.0


def _call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1))


def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


class Attempt:
    """Writes a Route-A attempt layout turn by turn (request, response, receipt, trace)."""

    def __init__(self, root: Path, name: str = "D16_D9", *, action: str = "D16_D9", condition=None,
                 instruction: str = "Remove the leaked token from config.yaml; keep tests green."):
        self.dir = root / name
        self.control = self.dir / "service" / "control"
        self.control.mkdir(parents=True)
        self.action, self.condition = action, condition
        self.messages = [{"role": "system", "content": "harness system"},
                         {"role": "user", "content": instruction}]
        self.index = 0
        self.requests, self.trace, self.expert_io, self.points, self.calls = [], [], [], [], []
        self.task_ordinal = 0

    # -- one external request: the history so far, then D12's response ----------
    def turn(self, calls, results, *, remaining, elapsed=10.0, mode="auto", consult=None, text="",
             retry=False, executor_status=200):
        self.index += 1
        if not retry:
            self.task_ordinal += 1
        body = {"model": "fusion-moa-v01001-general", "messages": deepcopy(self.messages),
                "tools": [{"type": "function", "function": {"name": "Bash"}}],
                "metadata": {"task_id": "t", "moa": {"mode": mode}}}
        _save(self.control / f"request-{self.index:04d}.json", body)
        _save(self.control / f"effective-request-{self.index:04d}.json", body)
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = calls
        _save(self.control / f"response-{self.index:04d}.json",
              {"choices": [{"index": 0, "message": message,
                            "finish_reason": "tool_calls" if calls else "stop"}]})
        self.requests.append({"arrival_index": self.index, "status": "returned",
                              "remaining_agent_seconds_at_arrival": remaining,
                              "task_request_index": self.task_ordinal, "task_request": True,
                              "retry_of_previous_task_request": retry, "execution_mode": mode})
        record = {"schema_version": TRACE, "executor_status_code": executor_status, "elapsed_seconds": elapsed,
                  "analyst": {"attempted": False, "status": "not_admitted"}}
        if consult is not None:
            capture, detail = self._consult(consult, mode)
            if consult.get("trace_slot", "collective") == "collective":
                record["collective"] = {**detail, "trigger": mode}
            else:
                record["analyst"] = {"attempted": True, "review": detail}
            self.expert_io.append(capture)
        self.trace.append(record)
        if calls:
            self.messages.append(deepcopy(message))
            for call, result in zip(calls, results):
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            self.calls.extend(calls)

    def _consult(self, spec, mode):
        view = spec.get("view", "candidate_packet")
        views = build_expert_views(view, self.messages, self.messages, budgets=spec.get("budgets"),
                                   baseline_packet=independent_packet)
        memo = spec.get("memo", "NEXT ACTION: read config.yaml. VERIFIED STATE: listed. UNRESOLVED: edit.")
        experts, candidates = [], []
        for actor, item in spec["experts"].items():
            status, output = item[0], item[1]
            error_type = item[2] if len(item) > 2 else None
            packet = views.context_by_actor[actor] if actor in ("D16", "D9") else review_packet(
                self.messages, self.messages, memo)
            usage = (spec.get("usage_by_actor") or {}).get(
                actor, spec.get("usage", {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}))
            candidate = {"role": {"D16": "implementation_contributor", "D9": "independent_path_solver",
                                  "D13": "state_checker"}[actor], "actor": actor, "model": f"m-{actor}",
                         "status": status, "content": output if status in ("ok", "truncated") else "",
                         "finish_reason": "length" if status == "truncated" else "stop" if status == "ok" else None,
                         "usage": usage if status in ("ok", "truncated") else {},
                         "elapsed_seconds": 3.0, "request_count": 1}
            if status in ("timeout", "error"):
                candidate["error_type"] = error_type or ("ReadTimeout" if status == "timeout" else "HTTPStatusError")
            candidates.append(candidate)
            experts.append({**{k: v for k, v in candidate.items() if k != "content"},
                            "output": candidate["content"],
                            "input_messages": [{"role": "system", "content": "role instruction"},
                                               {"role": "user", "content": json.dumps(
                                                   packet, ensure_ascii=False, separators=(",", ":"))}]})
        context = {**views.public_summary(), "fallback_error": None, "requested_mode": view,
                   "assignment_source": "controller_point" if spec.get("annotation") else "source_profile"}
        guidance = review_guidance(memo, candidates)
        memo_meta = {"status_code": spec.get("memo_status", 200), "finish_reason": "stop",
                     "usage": spec.get("memo_usage", {}), "content_chars": len(memo),
                     "elapsed_seconds": spec.get("memo_elapsed", 4.5)}
        capture = {"schema_version": "fusion.v01011.expert_io.v1", "recorded_at": "2026-11-06T00:00:00+00:00",
                   "task_id": "t", "consult_sequence": len(self.expert_io) + 1, "requested_mode": mode,
                   "annotation": spec.get("annotation"), "raw_message_count": len(self.messages),
                   "executor_message_count": len(self.messages), "status": "memo_only_ready",
                   "error_type": None, "expert_context": context, "view_private": views.meta,
                   "memo": {"text": memo, **memo_meta}, "experts": experts, "guidance": guidance,
                   "elapsed_seconds": 20.0}
        detail = {"strategy": "proposal_review", "status": "memo_only_ready", "proposal": memo_meta,
                  "expert_context": context, "elapsed_seconds": 20.0,
                  "candidates": [{**{k: v for k, v in c.items() if k != "content"},
                                  "content_chars": len(c["content"])} for c in candidates]}
        if spec.get("annotation") is not None:
            self.points.append({"point_index": spec["annotation"]["point_index"],
                                "task_request_index": spec["annotation"]["task_request_index"],
                                "action": self.action, "context_view": spec["annotation"].get("context_view"),
                                "status": "consulted", "attempted": True, "consumed": True,
                                "arrival_index": self.index, "detail": {}, "calls": [],
                                "dispatch": [{"actor": "D16"}, {"actor": "D9"}]})
        return capture, detail

    def finish(self, *, reward=1, agent_status="completed", wall=600.0, expert_io=True, receipt=True,
               consult_points=True, trace=True, usage_calls=None, verifier_status=None, extra_points=(),
               endpoint=None):
        assignment = {"action": self.action, "condition": self.condition, "run_id": "r", "trial_id": "tr",
                      "attempt_id": "a", "order_index": 0, "assignment_id": "as"}
        _save(self.dir / "assignment.json", assignment)
        if receipt:
            final = {"schema_version": "fusion.randomized_trial.controller.v1", "assignment": assignment,
                     "target_status": "consulted", "arrivals": self.index,
                     "external_task_requests": self.task_ordinal, "requests": self.requests, "errors": []}
            if consult_points:
                final["consult_points"] = self.points + list(extra_points)
            _jsonl(self.control / "controller-receipts.jsonl", [{"schema_version": "partial"}, final])
        if trace:
            _jsonl(self.dir / "service" / "gateway.jsonl", [{"schema_version": "other_record"}, *self.trace])
        if expert_io:
            _jsonl(self.dir / "service" / "expert-io.jsonl", self.expert_io)
        if endpoint is not None:
            _save(self.dir / "service" / "endpoint.json", endpoint)
        _save(self.dir / "agent-clock.json", {"agent_seconds": AGENT_SECONDS})
        calls = usage_calls if usage_calls is not None else [
            {"actor": "D12", "purpose": "executor", "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                                                             "total_tokens": 1050}},
            {"actor": "D16", "purpose": "review", "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                                           "total_tokens": 120}}]
        status = verifier_status or ("pass" if reward == 1 else "fail" if reward == 0 else "unscored")
        _save(self.dir / "result.json", {
            "assignment": assignment, "agent_status": agent_status, "reward": reward,
            "agent_wall_seconds": wall, "domain": "real_model_intervention", "real_llm": True,
            "official_verifier": {"status": status, "reward": reward, "reason": "fixture",
                                  "test_count": 2 if reward is not None else None},
            "resources": {"model_calls": calls}, "model_tokens": 70 if reward is not None else None})
        return self.dir


D16_GIVEN = ("CHANGE: replace the leaked token in config.yaml.\nBASIS: the requirement names "
             "config.yaml and the listing shows it.\nNEXT STEP: Read config.yaml before editing.")
D9_NOVEL = ("ROUTE: purge unreachable history.\nBASIS: a leaked token may survive in old objects.\n"
            "NEXT STEP: run `git reflog expire --expire=now --all` then `git gc --prune=now`.")
D16_NO_OVERLAP = ("CHANGE: after editing /app/config.yaml add helper unit_test_helper in tests/helpers.py.\n"
                  "NEXT STEP: create tests/helpers.py.")


def standard_attempt(root: Path, name="D16_D9", *, condition="m2c1_fixture", **finish):
    """Six D12 turns, an annotated point consult at request 2 and an auto consult at request 5."""
    action = name if name in ("NO_COLLABORATION", "D16_ONLY", "D9_ONLY", "D16_D9") else "D16_D9"
    attempt = Attempt(root, name, action=action, condition=condition)
    attempt.turn([_call("call_1", "Bash", {"command": "ls -la /app && git status"})],
                 ["config.yaml\nrun.py\nOn branch master"], remaining=880.0, mode="initial_panel")
    attempt.turn([_call("call_2", "Read", {"file_path": "/app/config.yaml"})], ["token: abc123"],
                 remaining=800.0, elapsed=40.0, mode="always", consult={
                     "annotation": {"point_index": 0, "task_request_index": 2, "assigned_action": "D16_D9",
                                    "assignment_id": "as", "context_view": None},
                     "experts": {"D16": ("ok", D16_GIVEN), "D9": ("ok", D9_NOVEL), "D13": ("ok", "STATE_OK")}})
    attempt.turn([_call("call_3", "Edit", {"file_path": "/app/config.yaml", "old_string": "abc123",
                                           "new_string": "<redacted>"})],
                 ["The file /app/config.yaml has been updated."], remaining=600.0, elapsed=30.0)
    attempt.turn([_call("call_4", "Bash", {"command": "git reflog expire --expire=now --all && git gc --prune=now"})],
                 ["error: unknown option `expire=now'"], remaining=500.0)
    attempt.turn([_call("call_5", "Bash", {"command": "ls -la /app && git status"}),
                  _call("call_6", "Bash", {"command": "cd /app && python -m pytest -q"})],
                 ["config.yaml\nrun.py", "2 passed in 0.10s"], remaining=300.0, consult={
                     "view": "static_shards", "trace_slot": "analyst",
                     "experts": {"D16": ("ok", D16_NO_OVERLAP), "D9": ("timeout", ""), "D13": ("ok", "STATE_OK.")}})
    attempt.turn([], [], remaining=200.0, text="Done.")
    return attempt.finish(**finish)


def _profile(run: Path, **fields):
    _save(run / "model-profile.json", {"D12_BASE_URL": "http://127.0.0.1:19280/v1", "FUSION_PORT": "19125",
                                       "V0948_D12_MODEL": "m-D12", "V0948_D16_MODEL": "m-D16", **fields})
    _save(run / "registration.json", {"protocol": {"agent_seconds": AGENT_SECONDS}, "domain": "real_model_intervention",
                                      "real_llm": True})


def _expert(consult, actor):
    return next(e for e in consult["experts"] if e["actor"] == actor)


class TokenizerTests(unittest.TestCase):
    def test_commands_paths_identifiers_and_generic_filters(self):
        self.assertEqual(A.command_tokens("cd /app && git -C repo gc --prune=now | tail -3"), {"git gc"})
        self.assertEqual(A.command_tokens("sudo FOO=1 python3 -m pytest -q; timeout 5 sed -i s/a/b/ x.py"),
                         {"python -m pytest", "sed"})
        self.assertEqual(A.command_tokens("frobnicate --all", known_only=True), set())
        tokens = A.text_tokens("Edit /app/src/main.py:12 and `self.foo_bar()`; see /app and and/or "
                               "1/2 --prune=now https://example.org/x")
        self.assertEqual(tokens["path"], {"/app/src/main.py"})
        self.assertIn("self.foo_bar", tokens["identifier"])
        self.assertEqual(tokens["option"], {"--prune"})
        self.assertEqual(tokens["url"], {"https://example.org/x"})
        self.assertEqual(A.path_token("/app"), None)
        self.assertEqual(A.path_token("./run.sh"), "run.sh")

    def test_expert_tokens_cover_code_spans_labels_and_proposed_calls(self):
        output = ("NEXT STEP: git fsck --lost-found\n```bash\nsqlite3 data.db .recover\n```\n"
                  "Then `rg TODO src/`\n[Read-only proposed tool calls; none executed]\n"
                  + json.dumps([_call("p1", "Bash", {"command": "make test"})]))
        tokens = A.expert_tokens(output)
        self.assertTrue({"git fsck", "sqlite3", "rg", "make test"} <= tokens["command"])
        self.assertIn("data.db", tokens["path"])
        self.assertIn("--lost-found", tokens["option"])

    def test_no_op_markers_presence_boundaries_and_decisive_tokens(self):
        for text, marker in (("NO_CHANGE", "NO_CHANGE"), (" `NO_ALTERNATIVE` ", "NO_ALTERNATIVE"),
                             ("STATE_OK.", "STATE_OK"), ("**STATE_OK**", "STATE_OK"), ("NO_CHANGE needed", None),
                             ("", None), (None, None)):
            self.assertEqual(A.no_op_marker(text), marker, text)
        self.assertTrue(A.token_present("path", "config.yaml", "cat /app/config.yaml"))
        self.assertFalse(A.token_present("path", "config.yaml", "cat /app/config.yaml.bak2"))
        self.assertTrue(A.token_present("command", "git gc", "run git --no-pager gc --prune=now"))
        self.assertFalse(A.token_present("command", "git gc", "git gcx"))
        self.assertTrue(A.token_present("identifier", "foo_bar", "self.foo_bar = 1"))
        # Generic utilities and lone options never decide a linkage label.
        for kind, token, decisive in (("option", "--all", False), ("command", "grep", False),
                                      ("command", "git", False), ("command", "python -c", False),
                                      ("command", "git fsck", True), ("command", "sqlite3", True),
                                      ("path", "config.yaml", True), ("identifier", "foo_bar", True)):
            self.assertEqual(A.decisive_token(kind, token), decisive, (kind, token))


class StrictWriteClassifierTests(unittest.TestCase):
    """F1: the analysis-own classifier behind first_modify (a heuristic, labelled as such)."""

    def test_read_only_lookalikes_are_not_writes(self):
        for command in ("git stash list", "git stash show -p", "git merge-base master c499730",
                        "git merge-base --is-ancestor a b", "git reflog --all", "git reflog --date=iso | head -40",
                        "git branch -a -v", "git tag", "git tag -l 'v*'", "git remote -v", "git config --get user.name",
                        "git fsck --lost-found --unreachable", "git log --oneline --all", "git show HEAD:f",
                        "python3 -c \"print(k, '->', v)\"", "awk '$1 > 5' data.txt", "grep -rn \"->\" src",
                        "cmd 2>/dev/null; other 2>&1 >/dev/null", "echo x >&2", "echo x &>/dev/null",
                        "[[ $a > 3 ]] && echo ok", "(( n > 5 )) && echo big", "sed -n '1,5p' f.txt",
                        "tar -tzf a.tgz", "unzip -l a.zip", "echo a | tee /dev/null", "diff <(sort a) <(sort b)",
                        "perl -MList::Util=sum -e 'print sum(1,2)'", "rsync -n -av a/ b/", "git clean -n",
                        "python3 - <<'EOF'\nopen('x', 'w').write('a > b')\nEOF\n"):
            with self.subTest(command=command):
                self.assertIsNone(A.shell_write(command)[0])

    def test_shell_level_writes(self):
        for command, reason in (
                ("printf 'secret\\n' > /app/secret.txt && cat /app/secret.txt", "shell_redirect"),
                ("cat > /app/x.py <<'EOF'\nprint('a > b')\nEOF\n", "shell_redirect"),
                ("echo $(date) >> log.txt", "shell_redirect"),
                ("cd /app && sed -i \\\n  -e 's/a/b/' f.yaml", "file_utility:sed -i"),
                ("perl -pi -e 's/a/b/' f", "file_utility:perl -i"),
                ("find . -name '*.pyc' -exec rm {} \\;", "file_utility:rm"),
                ("ls *.tmp | xargs rm", "file_utility:rm"), ("mkdir -p /srv/git", "file_utility:mkdir"),
                ("echo a | tee out.txt", "file_utility:tee"), ("tar xzf a.tgz", "archive:tar"),
                ("bash -c 'echo hi > /tmp/f'", "shell_redirect"),
                ("git merge c499730 -m 'merge'", "git merge"), ("git checkout --theirs -- f && git add f", "git checkout"),
                ("git reflog expire --expire=all --all && git gc --prune=now", "git reflog"),
                ("git stash", "git stash"), ("git branch feature", "git branch"), ("git tag v1", "git tag"),
                ("git config user.name x", "git config"), ("git init --bare /srv/git/x.git", "git init"),
                ("git update-server-info", "git update-server-info"),
                ("pip install -e .", "package:pip"), ("python3 -m pip install numpy", "package:pip"),
                ("apt-get -y install nginx", "package:apt-get"), ("useradd git", "system:useradd")):
            with self.subTest(command=command):
                self.assertEqual(A.shell_write(command)[0], reason)

    def test_unclassified_execution_and_tool_level_writes(self):
        self.assertEqual(A.shell_write("python3 script.py")[1], "interpreter")
        self.assertEqual(A.shell_write("sqlite3 db.sqlite \"DELETE FROM t\"")[1], "sql_client")
        self.assertEqual(A.shell_write("./run_tests.sh")[1], "script")
        self.assertEqual(A.shell_write("make -j2")[1], "build_or_test")
        for name, write in (("Write", "tool:Write"), ("Edit", "tool:Edit"), ("MultiEdit", "tool:MultiEdit"),
                            ("NotebookEdit", "tool:NotebookEdit"), ("Read", None), ("TodoWrite", None),
                            ("Grep", None)):
            self.assertEqual(A.call_write_class(_call("c", name, {"file_path": "/app/x"}))["write"], write, name)
        self.assertEqual(A.call_write_class(_call("c", "Bash", {"command": "git stash list"})),
                         {"write": None, "unclassified": None})


class AttemptAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_per_attempt_counts_outcome_and_first_modify(self):
        run = self.root / "run"
        _profile(run)
        result = A.analyze_attempt(standard_attempt(run), k=3)
        self.assertFalse(result["causal_claims"])
        self.assertEqual(result["analysis_kind"], "descriptive_lexical_observational")
        self.assertEqual(result["tool"]["sha256"], hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest())
        self.assertEqual(result["attempt_state"], "finished")
        self.assertEqual(result["requests"]["arrivals"], 6)
        self.assertEqual(result["requests"]["responses"], 6)
        self.assertEqual(result["requests"]["text_only_responses"], 1)
        self.assertEqual(result["d12_tool_calls"]["by_tool"], {"Bash": 4, "Edit": 1, "Read": 1})
        self.assertEqual(result["d12_tool_calls"]["executed_matched_by_call_id"], 6)
        self.assertEqual(result["d12_tool_calls"]["strict_writes"], 2)  # Edit + git reflog expire/gc
        self.assertEqual(result["tool_results"]["total"], 6)
        self.assertEqual(result["tool_results"]["error_signal"], 1)
        self.assertEqual(result["tool_results"]["by_tool"]["Bash"], {"results": 4, "error_signal": 1})
        for kind in ("issued", "executed"):
            repeats = result["repeated_tool_calls"][kind]
            self.assertEqual((repeats["repeated_call_count"], repeats["distinct_repeated_signatures"]), (1, 1))
            self.assertEqual(repeats["by_tool"], {"Bash": 1})
        first = result["first_modify"]
        self.assertEqual((first["method"], first["heuristic"], first["write_reason"]),
                         (A.WRITE_CLASSIFIER_VERSION, True, "tool:Edit"))
        self.assertEqual((first["tool_name"], first["request_index"], first["d12_turn_index"],
                          first["tool_call_ordinal"], first["task_request_index"]), ("Edit", 3, 3, 3, 3))
        self.assertEqual(first["elapsed_seconds_at_request_arrival"], 300.0)
        self.assertEqual(first["elapsed_share_at_request_arrival"], 0.5)
        self.assertEqual(first["elapsed_seconds_at_response"], 330.0)
        self.assertEqual(result["inputs"]["gateway_trace_request_association"], "positional")
        outcome = result["outcome"]
        self.assertEqual((outcome["agent_status"], outcome["agent_wall_seconds"], outcome["official"]["reward"],
                          outcome["official"]["pass"]), ("completed", 600.0, 1, True))
        self.assertEqual(result["model_identity"]["model_variant"], "reference_baseline")
        self.assertNotIn("D12_BASE_URL", result["model_identity"]["profile_fields"])
        self.assertNotIn("FUSION_PORT", result["model_identity"]["profile_fields"])
        self.assertEqual(result["model_identity"]["identity_basis"], "model-profile.json")
        self.assertEqual(result["model_tokens"]["completion_tokens"], 70)
        self.assertEqual((result["model_tokens"]["d12_completion_tokens"],
                          result["model_tokens"]["expert_completion_tokens"]), (50, 20))
        self.assertTrue(result["model_tokens"]["usage_complete"])
        self.assertEqual(result["model_tokens"]["result_model_tokens"], 70)
        self.assertFalse(result["infrastructure"]["excluded_from_primary"])
        json.dumps(result, allow_nan=False)

    def test_first_modify_ignores_read_only_lookalikes_and_unexecuted_calls(self):
        attempt = Attempt(self.root, "lookalike", condition="c")
        for index, command in enumerate(("git status && git stash list && git branch -a",
                                         "git merge-base master abc && git reflog --all",
                                         "python3 -c \"print(k, '->', v)\"", "awk '$1 > 5' data.txt | sort",
                                         "printf 'x' > /app/secret.txt"), 1):
            attempt.turn([_call(f"c{index}", "Bash", {"command": command})], ["out"], remaining=900.0 - 50 * index)
        attempt.turn([], [], remaining=500.0, text="done")
        first = A.analyze_attempt(attempt.finish())["first_modify"]
        self.assertEqual((first["request_index"], first["write_reason"]), (5, "shell_redirect"))
        self.assertEqual(first["earlier_calls_with_unclassified_execution"], 2)
        self.assertEqual(first["earlier_unclassified_by_reason"], {"interpreter": 2})
        # A Write issued in the last response but never executed is not a modification.
        unexecuted = Attempt(self.root, "unexecuted", condition="c")
        unexecuted.turn([_call("u1", "Bash", {"command": "ls"})], ["a"], remaining=800.0)
        unexecuted.turn([_call("u2", "Write", {"file_path": "/app/x", "content": "y"})], [], remaining=700.0)
        result = A.analyze_attempt(unexecuted.finish())
        self.assertIsNone(result["first_modify"])
        self.assertFalse(result["d12_tool_calls"]["calls"][-1]["executed"])

    def test_consult_summary_statuses_triggers_packets_and_memo(self):
        result = A.analyze_attempt(standard_attempt(self.root))
        consults = result["consults"]
        self.assertEqual((consults["source"], consults["count"], consults["gateway_trace_count"],
                          consults["captured_count"], consults["capture_incomplete"]),
                         ("expert_io", 2, 2, 2, False))
        self.assertEqual(consults["by_trigger"], {"always": 1, "auto": 1})
        self.assertEqual(consults["by_trigger_class"], {"auto": 1, "forced_point": 1})
        self.assertEqual(consults["by_annotation"], {"point_0": 1, "unannotated": 1})
        self.assertEqual(consults["observed_view_modes"], {"candidate_packet": 1, "static_shards": 1})
        self.assertEqual(consults["expert_status"]["D9"]["timeout"], 1)
        self.assertEqual(consults["expert_status"]["D9"]["timeout_rate"], 0.5)
        self.assertEqual(consults["expert_timeout_rate"], round(1 / 6, 6))
        self.assertEqual(set(consults["packet_chars_mean"]), {"candidate_packet", "static_shards", "review_packet"})
        self.assertEqual(consults["memo_elapsed_seconds"], {"mean": 4.5, "total": 9.0, "known": 2, "missing": 0})
        self.assertEqual(consults["linkage_labels"]["delivered"],
                         {"no_op": 2, "no_overlap": 1, "novel_to_trajectory": 1, "overlap_in_trajectory": 1})
        self.assertEqual(consults["linkage_labels"]["undelivered"], {"unavailable:no_output": 1})
        # Packet-relative labels are kept per view only.
        self.assertEqual(set(consults["packet_relative_labels_by_view"]), {"candidate_packet"})
        self.assertEqual(result["receipt"]["consult_points"][0]["dispatch_actors"], ["D16", "D9"])
        self.assertTrue(result["receipt"]["consult_points"][0]["reached"])
        first, second = result["consult_details"]
        self.assertEqual((first["task_request_index"], first["trigger_class"]), (2, "forced_point"))
        self.assertEqual((second["task_request_index"], second["trigger_class"]), (5, "auto"))

    def test_linkage_labels_relative_to_trajectory_and_window_cut(self):
        result = A.analyze_attempt(standard_attempt(self.root), k=3)
        first, second = result["consult_details"]
        self.assertEqual((first["request_index"], first["request_mapping"]), (2, "receipt.consult_points"))
        self.assertEqual((second["request_index"], second["request_mapping"]), (5, "raw_message_count"))
        self.assertEqual([c["request_index"] for c in first["next_d12_tool_calls"]], [2, 3, 4])
        given = _expert(first, "D16")["linkage"]
        self.assertEqual(given["label"], "overlap_in_trajectory")  # config.yaml is in the user requirement
        self.assertEqual(given["overlap_tokens"], ["config.yaml"])
        self.assertEqual(given["overlap"][0]["matched_call_tokens"], ["/app/config.yaml"])
        self.assertEqual(given["overlap"][0]["call_offsets"], [1, 2])
        self.assertTrue(given["overlap"][0]["in_d12_request_history"])
        self.assertEqual(given["packet_relative"], {"label": "in_packet", "novel_to_packet_tokens": [],
                                                    "comparable_across_views": False,
                                                    "view_mode": "candidate_packet"})
        novel = _expert(first, "D9")["linkage"]
        self.assertEqual(novel["label"], "novel_to_trajectory")
        self.assertEqual(sorted(novel["novel_to_trajectory_tokens"]), ["git gc", "git reflog"])
        self.assertTrue({"--expire", "--prune", "--all"} <= set(novel["overlap_tokens"]))
        self.assertFalse(any(o["decisive"] for o in novel["overlap"] if o["kind"] == "option"))
        self.assertTrue(all(o["call_offsets"] == [3] for o in novel["overlap"]))
        d13 = _expert(first, "D13")
        self.assertEqual((d13["no_op"], d13["no_op_marker"], d13["linkage"]["label"]), (True, "STATE_OK", "no_op"))
        self.assertTrue(d13["delivered_to_d12"])
        self.assertEqual(d13["packet_mode"], "review_packet")
        later = _expert(second, "D16")["linkage"]
        self.assertEqual((later["label"], later["compared_call_count"], later["window_cut_at_next_consult"]),
                         ("no_overlap", 2, False))
        self.assertEqual(_expert(second, "D13")["no_op_marker"], "STATE_OK")
        timeout = _expert(second, "D9")
        self.assertEqual((timeout["status_class"], timeout["delivered_to_d12"], timeout["linkage"]["label"],
                          timeout["linkage"]["label_unavailable_reason"]), ("timeout", False, None, "no_output"))
        self.assertEqual(timeout["usage"], {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None})
        self.assertIsNone(timeout["given_ref_use"]["given_ref_count"])
        # K bounds the comparison window; a larger K stops at the next consult's request (5).
        narrow = A.analyze_attempt(self.root / "D16_D9", k=1)["consult_details"][0]
        self.assertEqual(_expert(narrow, "D9")["linkage"]["label"], "no_overlap")
        self.assertEqual(_expert(narrow, "D16")["linkage"]["label"], "overlap_in_trajectory")
        wide = A.analyze_attempt(self.root / "D16_D9", k=5)["consult_details"][0]
        self.assertEqual([c["request_index"] for c in wide["next_d12_tool_calls"]], [2, 3, 4])
        link = _expert(wide, "D16")["linkage"]
        self.assertEqual((link["window_cut_at_next_consult"], link["window_end_request_index"]), (True, 5))

    def test_adjacent_consults_never_share_d12_actions(self):
        """F8: the initial-panel consult's window ends where the point-2 consult begins."""
        attempt = Attempt(self.root, "adjacent", condition="c")
        expert = ("ok", "NEXT STEP: run `git fsck --lost-found` to list dangling objects.")
        attempt.turn([_call("a1", "Bash", {"command": "git status"})], ["clean"], remaining=880.0,
                     mode="initial_panel", consult={"experts": {"D16": expert, "D9": ("ok", "NO_ALTERNATIVE")}})
        attempt.turn([_call("a2", "Bash", {"command": "git fsck --lost-found"})], ["dangling blob x"],
                     remaining=800.0, mode="always", consult={
                         "annotation": {"point_index": 0, "task_request_index": 2, "context_view": None},
                         "experts": {"D16": expert, "D9": ("ok", "NO_ALTERNATIVE")}})
        attempt.turn([], [], remaining=700.0, text="done")
        first, second = A.analyze_attempt(attempt.finish(), k=3)["consult_details"]
        self.assertEqual([c["request_index"] for c in first["next_d12_tool_calls"]], [1])
        self.assertEqual(_expert(first, "D16")["linkage"]["label"], "no_overlap")
        self.assertTrue(_expert(first, "D16")["linkage"]["window_cut_at_next_consult"])
        self.assertEqual(_expert(second, "D16")["linkage"]["label"], "novel_to_trajectory")

    def test_linkage_unit_rules(self):
        history = A._Corpus([{"role": "user", "content": "Recover the lost commit"},
                             {"role": "assistant", "tool_calls": [_call("h1", "Bash", {"command": "git show abc123"})]}])
        memo = A._Corpus("NEXT ACTION: run git cat-file -p on the dangling blob")
        window = [{"offset": 1, "_tokens": A.call_tokens(_call("n1", "Bash", {
            "command": "git show abc123 --stat; git cat-file -p 52d1; git fsck --lost-found; grep -rn x --all"}))}]

        def label(output, packet=None, hist=history):
            tokens = A.expert_tokens(output)
            return A._linkage(output, tokens, A.no_op_marker(output), window, packet, memo, hist, 3, None)

        self.assertEqual(label("NEXT STEP: run `git show abc123`")["label"], "overlap_in_trajectory")  # history
        self.assertEqual(label("NEXT STEP: run `git cat-file -p 52d1`")["label"], "overlap_in_trajectory")  # memo
        novel = label("NEXT STEP: run `git fsck --lost-found`")
        self.assertEqual((novel["label"], novel["novel_to_trajectory_tokens"]), ("novel_to_trajectory", ["git fsck"]))
        generic = label("NEXT STEP: `grep -rn TODO --all`")
        self.assertEqual((generic["label"], generic["decisive_overlap_tokens"]), ("generic_overlap_only", []))
        self.assertIsNone(generic["packet_relative"]["label"])
        unavailable = label("NEXT STEP: run `git fsck --lost-found`", hist=None)
        self.assertEqual((unavailable["label"], unavailable["label_unavailable_reason"]),
                         (None, "d12_request_history_unavailable"))
        packet_in = label("NEXT STEP: run `git fsck --lost-found`", packet=A._Corpus("git fsck --lost-found"))
        packet_out = label("NEXT STEP: run `git fsck --lost-found`", packet=A._Corpus("nothing relevant"))
        self.assertEqual((packet_in["label"], packet_in["packet_relative"]["label"]), ("novel_to_trajectory", "in_packet"))
        self.assertEqual((packet_out["label"], packet_out["packet_relative"]["label"]),
                         ("novel_to_trajectory", "novel_to_packet"))

    def test_trajectory_label_is_view_independent(self):
        """F3: the same expert output and D12 calls get the same main label under every view."""
        labels, packet_labels = {}, {}
        for mode in VIEW_MODES:
            attempt = Attempt(self.root / mode, "D16_D9", condition=f"ctx_{mode}",
                              instruction="Recover the commit that was lost after a checkout.")
            attempt.turn([_call("v1", "Bash", {"command": "git log --oneline"})], ["c4e38a1 init"], remaining=880.0)
            attempt.turn([_call("v2", "Bash", {"command": "git show c499730"})], ["Move to Stanford\n" * 40],
                         remaining=800.0)
            attempt.turn([_call("v3", "Bash", {"command": "git status"})], ["clean"], remaining=700.0)
            attempt.turn([_call("v4", "Bash", {"command": "git show c499730 --stat"}),
                          _call("v5", "Bash", {"command": "git fsck --lost-found"})], ["s", "f"], remaining=600.0,
                         mode="always", consult={
                             "view": mode, "memo": "NEXT ACTION: merge the commit.",
                             "annotation": {"point_index": 0, "task_request_index": 4, "context_view": None},
                             "experts": {"D16": ("ok", "NEXT STEP: run `git show c499730` again."),
                                         "D9": ("ok", "NEXT STEP: run `git fsck --lost-found`.")}})
            attempt.turn([], [], remaining=500.0, text="done")
            consult = A.analyze_attempt(attempt.finish())["consult_details"][0]
            labels[mode] = {a: _expert(consult, a)["linkage"]["label"] for a in ("D16", "D9")}
            packet_labels[mode] = _expert(consult, "D16")["linkage"]["packet_relative"]["label"]
            self.assertEqual(_expert(consult, "D16")["given_ref_use"]["view_mode"], mode)
            self.assertFalse(_expert(consult, "D16")["given_ref_use"]["comparable_across_views"])
        for mode in VIEW_MODES:
            self.assertEqual(labels[mode], {"D16": "overlap_in_trajectory", "D9": "novel_to_trajectory"}, mode)
        # The packet-relative label differs by construction: the candidate packet lacks the older git show.
        self.assertEqual(packet_labels["candidate_packet"], "novel_to_packet")
        self.assertEqual(packet_labels["full_history"], "in_packet")
        matrix = A.analyze_matrix([self.root])
        for row in matrix["conditions"]:
            self.assertEqual(set(row["packet_relative_labels_by_view"]) - {"review_packet"},
                             {row["condition"][4:]})

    def test_given_ref_lexical_use_is_per_view(self):
        result = A.analyze_attempt(standard_attempt(self.root))
        first, second = result["consult_details"]
        d16 = _expert(first, "D16")
        self.assertEqual(d16["refs"]["source"], "view_private")
        self.assertEqual((d16["refs"]["raw"], d16["refs"]["summarized"]), (2, 0))
        use = {r["ref"]: r for r in d16["given_ref_use"]["refs"]}
        self.assertEqual(set(use), {"user:1", "tool:call_1"})
        self.assertTrue(use["user:1"]["used_lexical"] and use["tool:call_1"]["used_lexical"])
        self.assertIn("path:config.yaml", use["user:1"]["matched_features"])
        d9 = {r["ref"]: r for r in _expert(first, "D9")["given_ref_use"]["refs"]}
        self.assertFalse(d9["user:1"]["used_lexical"] or d9["tool:call_1"]["used_lexical"])
        shard = _expert(second, "D16")
        self.assertEqual(shard["refs"]["source"], "view_private")
        meta = next(r for r in A._read_jsonl(self.root / "D16_D9" / "service" / "expert-io.jsonl")[0]
                    if r["consult_sequence"] == 2)["view_private"]["actors"]["D16"]
        self.assertEqual((shard["refs"]["raw"], shard["refs"]["summarized"]),
                         (len(meta["raw_refs"]), len(meta["summarized_refs"])))
        self.assertTrue(all(r["resolved_in_packet"] for r in shard["given_ref_use"]["refs"]))
        self.assertEqual(_expert(first, "D13")["refs"]["source"], "packet_scan")
        by_view = result["consults"]["given_ref_lexical_use_by_view"]
        self.assertEqual(set(by_view), {"candidate_packet", "static_shards", "review_packet"})
        self.assertEqual({k: by_view["candidate_packet"][k] for k in ("given", "used", "non_no_op_given",
                                                                      "non_no_op_used")},
                         {"given": 4, "used": 2, "non_no_op_given": 4, "non_no_op_used": 2})
        self.assertEqual(by_view["review_packet"]["non_no_op_given"], 0)  # D13 STATE_OK is a no-op

    def test_summarized_shard_claims_resolve_to_their_observation(self):
        packet = {"user_requirements": [{"request_index": 1, "message": {"role": "user", "content": "fix it"}}],
                  "context_shards": [{"claims": [
                      {"ref": "user:1", "status": "requirement", "text": "user requirement"},
                      {"ref": "tool:abc123", "status": "observed",
                       "text": "[tool:abc123] Edit: /app/config.yaml -> returned (40 chars): updated"}]}]}
        index = A.packet_index(packet)
        self.assertEqual(index["tool:abc123"]["given_as"], "summarized")
        use = A._ref_use("tool:abc123", "summarized", index["tool:abc123"], "edit /app/config.yaml now",
                         A.expert_tokens("edit /app/config.yaml now"))
        self.assertTrue(use["used_lexical"])
        self.assertIn("path:/app/config.yaml", use["matched_features"])

    def test_capture_incomplete_takes_count_from_trace(self):
        """F6: a lost capture record is reported, its trace statuses kept, its linkage null."""
        attempt = standard_attempt(self.root)
        path = attempt / "service" / "expert-io.jsonl"
        rows = A._read_jsonl(path)[0]
        _jsonl(path, rows[:1])
        result = A.analyze_attempt(attempt)
        consults = result["consults"]
        self.assertEqual((consults["count"], consults["captured_count"], consults["gateway_trace_count"],
                          consults["capture_incomplete"]), (2, 1, 2, True))
        missing = result["consult_details"][1]
        self.assertEqual((missing["captured"], missing["request_index"], missing["trigger_class"]),
                         (False, 5, "auto"))
        self.assertEqual(_expert(missing, "D9")["status_class"], "timeout")
        self.assertIsNone(_expert(missing, "D16")["linkage"])
        self.assertEqual(consults["expert_status"]["D9"]["timeout"], 1)
        # The uncaptured consult still cuts the earlier consult's window.
        wide = A.analyze_attempt(attempt, k=5)["consult_details"][0]
        self.assertEqual(_expert(wide, "D16")["linkage"]["window_end_request_index"], 5)

    def test_cached_tokens_and_infrastructure_suspect_from_trace(self):
        attempt = Attempt(self.root, "cache", condition="c")
        attempt.turn([_call("k1", "Bash", {"command": "ls"})], ["a"], remaining=880.0)
        attempt.turn([_call("k2", "Bash", {"command": "ls -la"})], ["b"], remaining=800.0, mode="always", consult={
            "annotation": {"point_index": 0, "task_request_index": 2, "context_view": None},
            "usage_by_actor": {"D16": {"prompt_tokens": 900, "completion_tokens": 9, "total_tokens": 909,
                                       "prompt_tokens_details": {"cached_tokens": 640}},
                               "D9": {"prompt_tokens": 800, "completion_tokens": 8, "total_tokens": 808,
                                      "timings": {"cache_n": 512}}},
            "experts": {"D16": ("ok", "NO_CHANGE"), "D9": ("ok", "NO_ALTERNATIVE"),
                        "D13": ("timeout", "", "ReadTimeout")}})
        attempt.turn([], [], remaining=700.0, text="done")
        result = A.analyze_attempt(attempt.finish())
        consult = result["consult_details"][0]
        self.assertEqual((_expert(consult, "D16")["cached_tokens"], _expert(consult, "D16")["cached_tokens_source"]),
                         (640, "usage.prompt_tokens_details.cached_tokens"))
        self.assertEqual(_expert(consult, "D9")["cached_tokens"], 512)
        self.assertIsNone(_expert(consult, "D13")["cached_tokens"])
        # An expert budget timeout is not infrastructure; a D16 connect error or a D12 5xx is.
        self.assertFalse(result["infrastructure"]["infrastructure_suspect"])
        broken = Attempt(self.root, "broken", condition="c")
        broken.turn([_call("b1", "Bash", {"command": "ls"})], ["a"], remaining=880.0, executor_status=503)
        broken.turn([_call("b2", "Bash", {"command": "ls"})], ["a"], remaining=800.0, mode="always", consult={
            "annotation": {"point_index": 0, "task_request_index": 2, "context_view": None},
            "experts": {"D16": ("error", "", "ConnectError"), "D9": ("ok", "NO_ALTERNATIVE")}})
        infra = A.analyze_attempt(broken.finish())["infrastructure"]
        self.assertTrue(infra["infrastructure_suspect"] and infra["excluded_from_primary"])
        self.assertEqual(infra["suspect_reasons"], ["D12_executor_http_5xx", "D16_transport:ConnectError"])

    def test_old_run_without_expert_io_falls_back_to_trace(self):
        attempt = standard_attempt(self.root, expert_io=False)
        result = A.analyze_attempt(attempt)
        consults = result["consults"]
        self.assertFalse(result["inputs"]["expert_io"])
        self.assertEqual((consults["source"], consults["count"], consults["expert_io_records"],
                          consults["capture_incomplete"]), ("gateway_trace", 2, None, None))
        self.assertEqual(consults["by_trigger"], {"always": 1, "auto": 1})
        self.assertEqual(consults["expert_status"]["D9"]["timeout"], 1)
        self.assertIsNone(consults["linkage_labels"])
        self.assertIsNone(consults["given_ref_lexical_use_by_view"])
        self.assertEqual([c["captured"] for c in result["consult_details"]], [False, False])
        self.assertEqual([c["request_index"] for c in result["consult_details"]], [2, 5])
        self.assertTrue(all(e["linkage"] is None for c in result["consult_details"] for e in c["experts"]))
        self.assertEqual(consults["memo_elapsed_seconds"]["known"], 2)

    def test_bare_and_legacy_attempts_never_invent_values(self):
        bare = self.root / "bare"
        _save(bare / "result.json", {"agent_status": "infrastructure_error", "reward": None,
                                     "model_tokens": None, "assignment": {"action": "NO_COLLABORATION"}})
        result = A.analyze_attempt(bare)
        self.assertIsNone(result["consults"]["source"])
        self.assertIsNone(result["consults"]["count"])
        self.assertIsNone(result["consults"]["gateway_trace_count"])
        self.assertIsNone(result["first_modify"])
        self.assertIsNone(result["receipt"])
        self.assertIsNone(result["requests"]["arrivals"])
        self.assertIsNone(result["d12_tool_calls"]["total"])
        self.assertIsNone(result["tool_results"]["total"])
        self.assertIsNone(result["repeated_tool_calls"]["executed"])
        self.assertIsNone(result["model_tokens"]["completion_tokens"])
        self.assertIsNone(result["model_tokens"]["usage_complete"])
        self.assertFalse(result["outcome"]["official"]["scored"])
        self.assertIsNone(result["model_identity"]["model_variant"])
        self.assertTrue(result["infrastructure"]["infrastructure_error"])
        # A legacy receipt without consult_points: mapping falls back to task request ordinals.
        legacy = A.analyze_attempt(standard_attempt(self.root, "legacy", consult_points=False))
        self.assertIsNone(legacy["receipt"]["consult_points"])
        self.assertFalse(legacy["receipt"]["consult_points_present"])
        self.assertEqual(legacy["consult_details"][0]["request_mapping"], "receipt.task_request_index")
        self.assertEqual(legacy["consult_details"][0]["request_index"], 2)
        # No receipt at all: message counts still map; elapsed shares become null.
        plain = A.analyze_attempt(standard_attempt(self.root, "plain", receipt=False))
        self.assertEqual(plain["consult_details"][0]["request_mapping"], "raw_message_count")
        self.assertIsNone(plain["first_modify"]["elapsed_share_at_request_arrival"])
        self.assertIsNone(plain["first_modify"]["task_request_index"])

    def test_null_usage_and_verifier_timeout_counts_as_not_pass(self):
        attempt = standard_attempt(self.root, reward=None, agent_status="timeout", wall=900.4,
                                   verifier_status="timeout", usage_calls=[
                                       {"actor": "D12", "purpose": "executor",
                                        "usage": {"prompt_tokens": None, "completion_tokens": None,
                                                  "total_tokens": None}},
                                       {"actor": "D16", "purpose": "review", "usage": {}}])
        result = A.analyze_attempt(attempt)
        tokens = result["model_tokens"]
        self.assertEqual((tokens["model_calls"], tokens["calls_missing_usage"], tokens["usage_complete"]), (2, 2, False))
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "d12_completion_tokens",
                    "expert_completion_tokens", "result_model_tokens"):
            self.assertIsNone(tokens[key], key)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            self.assertIsNone(tokens["by_actor_purpose"]["D12/executor"][key])
        official = result["outcome"]["official"]
        self.assertEqual((official["status"], official["reward"], official["scored"], official["pass"],
                          official["outcome_class"]), ("timeout", None, True, False, "verifier_timeout"))
        self.assertEqual(result["outcome"]["agent_status"], "timeout")
        self.assertEqual(result["consult_details"][0]["memo"]["usage"]["completion_tokens"], None)

    def test_observations_fallback_for_tokens(self):
        attempt = standard_attempt(self.root)
        data = json.loads((attempt / "result.json").read_text())
        data.pop("resources")
        _save(attempt / "result.json", data)
        _jsonl(attempt / "service" / "observations.jsonl", [
            {"event_type": "decision_state", "data": {}},
            {"event_type": "resource_cost", "data": {"model_calls": [
                {"actor": "D12", "purpose": "executor", "usage": {"prompt_tokens": 5, "completion_tokens": 7,
                                                                   "total_tokens": 12}},
                {"actor": "D12", "purpose": "memo", "usage": {"prompt_tokens": 3, "completion_tokens": None,
                                                               "total_tokens": None}}]}}])
        tokens = A.analyze_attempt(attempt)["model_tokens"]
        self.assertEqual((tokens["source"], tokens["completion_tokens"], tokens["calls_missing_usage"]),
                         ("observations.jsonl", 7, 1))
        self.assertIsNone(tokens["by_actor_purpose"]["D12/memo"]["completion_tokens"])
        self.assertIsNone(tokens["d12_completion_tokens"])

    def test_malformed_lines_and_history_fallback_without_responses(self):
        attempt = standard_attempt(self.root)
        with (attempt / "service" / "expert-io.jsonl").open("a") as handle:
            handle.write("{not json\n")
        for path in (attempt / "service" / "control").glob("response-*.json"):
            path.unlink()
        result = A.analyze_attempt(attempt)
        self.assertEqual(result["inputs"]["expert_io_malformed_lines"], 1)
        self.assertEqual(result["inputs"]["d12_call_source"], "final_request_history")
        # The last request's history carries every executed call (positions after each consult).
        self.assertEqual(result["d12_tool_calls"]["total"], 6)
        self.assertIsNone(result["first_modify"]["request_index"])
        self.assertEqual(result["first_modify"]["write_reason"], "tool:Edit")
        first = result["consult_details"][0]
        self.assertEqual(_expert(first, "D9")["linkage"]["label"], "novel_to_trajectory")
        self.assertEqual(_expert(first, "D9")["linkage"]["compared_call_count"], 3)


def quick_attempt(trial: Path, *, condition, view, action="D16_D9", reward=1, wall=300.0, agent_status="completed",
                  verifier_status=None):
    """A three-turn attempt with one forced consult at task request 2 under ``view``."""
    attempt = Attempt(trial, action, action=action, condition=condition)
    attempt.turn([_call("q1", "Bash", {"command": "ls -la /app"})], ["config.yaml"], remaining=880.0,
                 mode="initial_panel")
    experts = {"D13": ("ok", "STATE_OK")}
    if action == "D16_D9":
        experts.update(D16=("ok", D16_GIVEN), D9=("ok", D9_NOVEL))
    attempt.turn([_call("q2", "Read", {"file_path": "/app/config.yaml"})], ["token: abc"], remaining=800.0,
                 mode="always", consult={"view": view, "experts": experts,
                                         "annotation": {"point_index": 0, "task_request_index": 2,
                                                        "context_view": None}})
    attempt.turn([_call("q3", "Edit", {"file_path": "/app/config.yaml", "old_string": "abc", "new_string": "x"})],
                 ["updated"], remaining=600.0)
    return attempt.finish(reward=reward, wall=wall, agent_status=agent_status, verifier_status=verifier_status,
                          extra_points=[{"point_index": 1, "task_request_index": 9, "action": action,
                                         "context_view": None, "status": "not_reached", "attempted": False,
                                         "consumed": False, "arrival_index": None}])


def matrix_job(run_root: Path, *, task, repeat, condition, view, limit=900.0, fill=None, session="s1",
               job_extra=None, summary=True, **attempt):
    job_id = f"rep{repeat}-{task}-{condition}"
    job = run_root / job_id
    fill = repeat > 2 if fill is None else fill
    _save(job / "protocol.json", {"task": task, "repeat": repeat, "optional_fill": fill, "condition": condition,
                                  "job_id": job_id, "agent_seconds": limit, "arms": ["D16_D9"],
                                  "analysis": {"primary_repeats": [1, 2]}})
    record = {"schema_version": JOB_SCHEMA, "job_id": job_id, "session": session, "status": "finished",
              "exit_code": 0, "models_after_job": {"all_ready": True, "missing": []},
              "infrastructure_failure": {"value": False, "reasons": []},
              "infrastructure_suspect": {"value": False, "reasons": []}, **(job_extra or {})}
    _save(job / "job.json", record)
    trial = job / "trial"
    _profile(trial)
    if summary:
        _save(trial / "summary.json", {"attempts": 1})
    quick_attempt(trial, condition=condition, view=view, **attempt)
    _save(job / "result.json", {"schema_version": JOB_SCHEMA, "job_id": job_id, "final": True})
    return job


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "matrix"

    def tearDown(self):
        self.tmp.cleanup()

    def _runs(self, second_profile=None):
        run_a = self.root / "run_static"
        _profile(run_a)
        standard_attempt(run_a, "D16_D9", condition="m2c1_static", reward=1, wall=500.0)
        standard_attempt(run_a, "D16_ONLY", condition="m2c1_static", reward=0, wall=700.0)
        run_b = self.root / "run_full"
        _profile(run_b, **(second_profile or {}))
        standard_attempt(run_b, "D16_D9", condition=None, reward=None, agent_status="timeout", wall=900.0)
        standard_attempt(run_b, "D9_ONLY", condition=None, reward=1, wall=300.0)

    def test_condition_aggregation_and_markdown(self):
        self._runs()
        matrix = A.analyze_matrix([self.root], k=3)
        self.assertFalse(matrix["mixed_model_identities"])
        self.assertEqual(matrix["attempt_count"], 4)
        conditions = {c["condition"]: c for c in matrix["conditions"]}
        self.assertEqual(set(conditions), {"m2c1_static", "run_full"})
        static = conditions["m2c1_static"]
        self.assertEqual((static["n"], static["pass_count"], static["not_pass_count"], static["unscored_count"]),
                         (2, 1, 1, 0))
        self.assertEqual(set(static["agent_seconds_by_limit"]), {"900"})
        self.assertEqual(static["agent_seconds_by_limit"]["900"]["median"], 600.0)
        self.assertEqual(static["condition_sources"], {"assignment.condition": 2})
        self.assertEqual(set(static["by_action"]), {"D16_D9", "D16_ONLY"})
        self.assertEqual(static["consults"]["total"], 4)
        self.assertEqual(static["expert_timeout_rate"], round(2 / 12, 6))
        self.assertEqual(static["linkage_labels"]["delivered"]["novel_to_trajectory"], 2)
        full = conditions["run_full"]
        self.assertEqual(full["condition_sources"], {"directory_ancestor": 2})
        self.assertEqual((full["pass_count"], full["unscored_count"]), (1, 1))
        timeout = full["agent_seconds_by_limit"]["900"]
        self.assertEqual((timeout["n"], timeout["censored"], timeout["median_censored_at_limit"]), (2, 1, True))
        self.assertEqual(full["agent_status"], {"completed": 1, "timeout": 1})
        labelled = A.analyze_matrix([self.root / "run_full"], label="m2c1_full")
        self.assertEqual([c["condition"] for c in labelled["conditions"]], ["m2c1_full"])
        single = A.analyze_matrix([self.root / "run_full"])
        self.assertEqual([c["condition"] for c in single["conditions"]], ["run_full"])
        markdown = A.render_markdown(matrix)
        self.assertIn("| identity | condition | action | n | pass |", markdown)
        self.assertIn("no causal effect is claimed", markdown)
        self.assertIn(matrix["tool"]["sha256"], markdown)
        self.assertIn("| m2c1_static | (all) | 2 | 1 | 1 | 0 | 0 | 0 | 4 |", markdown)
        self.assertNotIn("config.yaml", markdown)
        json.dumps(matrix, allow_nan=False)

    def test_refuses_to_pool_model_variants_unless_allowed(self):
        self._runs(second_profile={"FUSION_MODEL_VARIANT": "alternate_profile"})
        with self.assertRaises(A.MixedModelProfilesError):
            A.analyze_matrix([self.root])
        mixed = A.analyze_matrix([self.root], allow_mixed=True)
        self.assertTrue(mixed["mixed_model_identities"])
        self.assertEqual(len(mixed["model_identities"]), 2)
        # Never pooled: each condition row and block belongs to exactly one identity.
        self.assertEqual(len({c["identity_key"] for c in mixed["conditions"]}), 2)
        self.assertEqual(len(mixed["primary"]), 2)

    def test_missing_profile_counts_as_a_distinct_identity(self):
        self._runs()
        (self.root / "run_full" / "model-profile.json").unlink()
        with self.assertRaises(A.MixedModelProfilesError):
            A.analyze_matrix([self.root])

    def test_identity_from_profile_alone_and_endpoint_consistency(self):
        """F2: a sibling that failed before the gateway started (no endpoint.json) pools normally."""
        run = self.root / "run"
        _profile(run)
        endpoint = {"model_variant": "reference_baseline", "domain": "real_model_intervention", "real_llm": True,
                    "configured_models": {"D12": {"model": "m-D12"}, "D16": {"model": "m-D16"}}}
        standard_attempt(run, "D16_D9", condition="with", endpoint=endpoint)
        failed = run / "NO_COLLABORATION"
        _save(failed / "result.json", {"agent_status": "infrastructure_error", "reward": None,
                                       "domain": "real_model_intervention", "real_llm": True,
                                       "assignment": {"action": "NO_COLLABORATION", "condition": "without"}})
        matrix = A.analyze_matrix([self.root])
        self.assertEqual(len(matrix["model_identities"]), 1)
        identity = next(iter(matrix["model_identities"].values()))
        self.assertEqual(identity["identity_basis"], "model-profile.json")
        rows = {c["condition"]: c for c in matrix["conditions"]}
        self.assertEqual((rows["without"]["n"], rows["without"]["infrastructure_excluded_count"]), (1, 1))
        consistent = next(a for a in matrix["attempts"] if a["condition"] == "with")["model_identity"]
        self.assertTrue(consistent["endpoint_consistent"])
        # An endpoint that disagrees with the profile is refused (and never silently pooled).
        _save(run / "D16_D9" / "service" / "endpoint.json",
              {**endpoint, "configured_models": {"D12": {"model": "another-model"}}})
        with self.assertRaises(A.MixedModelProfilesError):
            A.analyze_matrix([self.root])
        allowed = A.analyze_matrix([self.root], allow_mixed=True)
        self.assertEqual(len(allowed["model_identities"]), 2)

    def test_interrupted_attempts_and_orphan_jobs_are_reported(self):
        """F5: no result.json (SIGKILL) is interrupted/unscored, never invisible."""
        run = self.root / "run"
        _profile(run)
        standard_attempt(run, "D16_D9", condition="with")
        killed = standard_attempt(run, "NO_COLLABORATION", condition="without")
        (killed / "result.json").unlink()
        orphan = self.root / "rep1-taskx-ctx_full_history"
        _save(orphan / "protocol.json", {"task": "taskx", "repeat": 1, "optional_fill": False,
                                         "condition": "ctx_full_history", "arms": ["D16_D9"], "agent_seconds": 900})
        _save(orphan / "job.json", {"schema_version": JOB_SCHEMA, "job_id": orphan.name, "status": "driver_terminated",
                                    "session": "s1"})
        _save(orphan / "interrupted.json", {"rerun": False})
        _profile(orphan / "trial")
        matrix = A.analyze_matrix([self.root])
        states = {a["condition"]: a["attempt_state"] for a in matrix["attempts"]}
        self.assertEqual(states, {"with": "finished", "without": "interrupted", "ctx_full_history": "not_created"})
        rows = {c["condition"]: c for c in matrix["conditions"]}
        self.assertEqual((rows["without"]["n"], rows["without"]["unscored_count"],
                          rows["without"]["interrupted_count"]), (1, 1, 1))
        job = next(a for a in matrix["attempts"] if a["condition"] == "ctx_full_history")
        self.assertEqual((job["block"]["task"], job["block"]["repeat"], job["block"]["required"]), ("taskx", 1, True))
        self.assertTrue(job["job"]["interrupted_marker"])
        self.assertEqual(job["job"]["status"], "driver_terminated")
        self.assertEqual(len(matrix["excluded_or_interrupted"]), 2)
        self.assertIsNone(job["outcome"]["official"]["pass"])

    def test_run_matrix_interruptions_never_block_or_pool(self):
        run = self.root / "run-01"
        matrix_job(run, task="A", repeat=1, condition="ctx_candidate_packet", view="candidate_packet")
        # The driver died after the runner wrote the attempt but before the job's final result.json.
        unfinished = matrix_job(run, task="A", repeat=1, condition="ctx_full_history", view="full_history")
        (unfinished / "result.json").unlink()
        # A job killed before run_cpu created trial/: no model identity, no attempt directory.
        bare = run / "rep2-A-ctx_full_history"
        _save(bare / "protocol.json", {"task": "A", "repeat": 2, "optional_fill": False,
                                       "condition": "ctx_full_history", "arms": ["D16_D9"], "agent_seconds": 900})
        _save(bare / "job.json", {"schema_version": JOB_SCHEMA, "job_id": bare.name, "status": "driver_terminated"})
        matrix = A.analyze_matrix([run])
        self.assertEqual(len(matrix["model_identities"]), 1)
        adopted = next(a for a in matrix["attempts"] if a["relative_dir"].startswith("rep2-"))
        self.assertEqual((adopted["attempt_state"], adopted["identity_adopted"]), ("not_created", True))
        (pool, primary), = matrix["primary"].items()
        incomplete = {(b["task"], b["repeat"]): b for b in primary["incomplete_blocks"]}
        self.assertEqual(incomplete[("A", 1)]["unusable"], {"ctx_full_history": "interrupted"})
        self.assertEqual(primary["blocks_complete"], 0)
        states = sorted(e["state"] for e in matrix["excluded_or_interrupted"])
        self.assertEqual(states, ["job_interrupted", "not_created"])

    def test_condition_fallback_skips_trial_and_action_directories(self):
        """F4: the 10-24 layout <task>/<condition>/[trial/]<ACTION> keeps conditions apart."""
        for task, nested in (("fix-git", True), ("sanitize", False)):
            for condition, reward in (("candidate", 1), ("review", 0)):
                base = self.root / task / condition
                parent = base / "trial" if nested else base
                if nested:
                    _profile(parent)
                else:
                    _profile(self.root / task)  # profile above the condition directory
                standard_attempt(parent, "D16_D9", condition=None, reward=reward)
        matrix = A.analyze_matrix([self.root])
        rows = {c["condition"]: c for c in matrix["conditions"]}
        self.assertEqual(set(rows), {"candidate", "review"})
        self.assertEqual((rows["candidate"]["n"], rows["candidate"]["pass_count"]), (2, 2))
        self.assertEqual((rows["review"]["n"], rows["review"]["pass_count"]), (2, 0))
        self.assertEqual(rows["candidate"]["condition_sources"], {"directory_ancestor": 2})
        self.assertEqual(rows["candidate"]["condition_fallback_dirs"], ["fix-git/candidate", "sanitize/candidate"])
        tasks = sorted({(b["task"], b["complete"]) for b in matrix["blocks"]})
        self.assertEqual(tasks, [("fix-git", True), ("sanitize", True)])

    def test_ambiguous_condition_fallbacks_are_refused(self):
        task_named = self.root / "a" / "git-leak-recovery" / "trial"
        _save(task_named / "registration.json", {"protocol": {"task": "git-leak-recovery", "agent_seconds": 900}})
        standard_attempt(task_named, "D16_D9", condition=None)
        with self.assertRaises(A.AmbiguousConditionError):
            A.analyze_matrix([self.root / "a"])
        self.assertEqual(A.analyze_matrix([self.root / "a"], label="with")["conditions"][0]["condition"], "with")
        standard_attempt(self.root / "b" / "x" / "cond", "D16_D9", condition=None)
        standard_attempt(self.root / "b" / "cond", "D16_D9", condition=None)
        with self.assertRaises(A.AmbiguousConditionError):
            A.analyze_matrix([self.root / "b"])
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(A.main(["matrix", str(self.root / "b")]), 2)
        self.assertIn("different depths", err.getvalue())

    def test_block_aware_primary_fill_censoring_and_exclusions(self):
        """Design F6: complete required blocks only, censored time, fill and infra kept apart."""
        run = self.root / "run-01"
        conditions = ("ctx_candidate_packet", "ctx_full_history")
        jobs = []
        for task, limit in (("A", 900.0), ("B", 1800.0)):
            for repeat in (1, 2, 3):
                for condition in conditions:
                    jobs.append({"id": f"rep{repeat}-{task}-{condition}", "task": task, "repeat": repeat,
                                 "optional_fill": repeat == 3, "condition": condition, "agent_seconds": limit})
        _save(run / "schedule.json", {"schedule_hash": "h", "jobs": jobs, "analysis_tool": {
            "module": "collective_context.analysis", "k": 3,
            "sha256": hashlib.sha256(Path(A.__file__).read_bytes()).hexdigest()}})
        matrix_job(run, task="A", repeat=1, condition="ctx_candidate_packet", view="candidate_packet", wall=300.0)
        matrix_job(run, task="A", repeat=1, condition="ctx_full_history", view="full_history", wall=400.0,
                   session="s2")
        matrix_job(run, task="A", repeat=2, condition="ctx_candidate_packet", view="candidate_packet", reward=0,
                   wall=901.2, agent_status="timeout")
        matrix_job(run, task="A", repeat=2, condition="ctx_full_history", view="full_history", wall=500.0)
        matrix_job(run, task="B", repeat=1, condition="ctx_candidate_packet", view="candidate_packet", limit=1800.0,
                   wall=1000.0)
        matrix_job(run, task="B", repeat=1, condition="ctx_full_history", view="full_history", limit=1800.0,
                   wall=1100.0, job_extra={"models_after_job": {"all_ready": False, "missing": ["D16"]},
                                           "infrastructure_suspect": {"value": True,
                                                                      "reasons": ["post_job_endpoint_probe_failed:D16"]}})
        matrix_job(run, task="A", repeat=3, condition="ctx_full_history", view="full_history", wall=1050.0)
        matrix = A.analyze_matrix([run])
        self.assertEqual(matrix["pins"][0]["tool_matches_pin"], True)
        self.assertEqual(matrix["pins"][0]["k_matches_pin"], True)
        (pool, primary), = matrix["primary"].items()
        self.assertEqual((primary["blocks_total"], primary["blocks_complete"], primary["blocks_not_started"]), (4, 2, 1))
        incomplete = {(b["task"], b["repeat"]): b for b in primary["incomplete_blocks"]}
        self.assertEqual(incomplete[("B", 1)]["unusable"], {"ctx_full_history": "infrastructure_suspect"})
        self.assertEqual(incomplete[("B", 2)]["missing"], list(conditions))
        candidate, full = (primary["by_condition"][c] for c in conditions)
        self.assertEqual((candidate["n_blocks"], candidate["pass"], full["pass"]), (2, 1, 2))
        time = candidate["agent_seconds_by_limit"]["900"]
        self.assertEqual((time["n"], time["censored"], time["median"], time["median_censored_at_limit"]),
                         (2, 1, None, True))
        self.assertEqual((time["restricted_mean"], time["restricted_mean_is_lower_bound"]), (600.0, True))
        self.assertEqual(full["agent_seconds_by_limit"]["900"]["median"], 450.0)
        self.assertNotIn("1800", candidate["agent_seconds_by_limit"])  # task B's only block is incomplete
        self.assertEqual(candidate["agent_time_fraction_of_limit"]["censored"], 1)
        contrast, = primary["paired_contrasts"]
        self.assertEqual((contrast["a"], contrast["b"], contrast["a_only_pass"], contrast["b_only_pass"],
                          contrast["both_pass"], contrast["exact_sign_test_two_sided_p"]),
                         ("ctx_full_history", "ctx_candidate_packet", 1, 0, 1, 1.0))
        self.assertEqual((contrast["agent_time"]["a_faster"], contrast["agent_time"]["b_faster"]), (1, 1))
        # Fill repeat 3 is never pooled into the primary table (design review t_pool repro).
        self.assertEqual(full["n_blocks"], 2)
        self.assertEqual(matrix["fill"][pool]["blocks_complete"], 0)
        # Sensitivity rows: split block dropped; the infrastructure-suspect B/1 block is NOT re-added
        # (analysis_plan: only blocks whose sole defect is unscored attempts are re-added).
        self.assertEqual(primary["split_blocks"], [{"task": "A", "repeat": 1, "sessions": ["s1", "s2"]}])
        self.assertEqual(primary["sensitivity"]["without_split_blocks"]["blocks"], 1)
        readded = primary["sensitivity"]["unscored_readded_as_not_pass"]
        self.assertEqual((readded["blocks"], readded["by_condition"]["ctx_full_history"]["pass"]), (2, 2))
        excluded = {e["attempt"]: e for e in matrix["excluded_or_interrupted"]}
        self.assertTrue(any("post_job_endpoint_probe_failed" in " ".join(e["infrastructure"]["suspect_reasons"])
                            for e in excluded.values()))
        # Delivery and reach tables leave the infrastructure-excluded attempt out.
        delivery = matrix["delivery"]
        self.assertEqual(delivery["excluded_infrastructure_attempts"], 1)
        rows = {(r["condition"], r["task_request_ordinal"], r["actor"]): r for r in delivery["rows"]}
        row = rows[("ctx_full_history", 2, "D16")]
        self.assertEqual((row["n"], row["status"]["ok"], row["delivered"], row["view_requested"]),
                         (3, 3, 3, "full_history"))
        self.assertEqual(row["view_effective"], {"full_history": 3})
        self.assertGreater(row["packet_chars"]["median"], 0)
        reach = {(r["condition"], r["point_index"]): r for r in matrix["reach"]["forced_points"]}
        self.assertEqual((reach[("ctx_candidate_packet", 0)]["reached"], reach[("ctx_candidate_packet", 1)]["reached"]),
                         (3, 0))
        markdown = A.render_markdown(matrix)
        self.assertIn("## Primary: complete required (task, repeat) blocks", markdown)
        self.assertIn(">=900s (timeout)", markdown)
        self.assertIn("excluded: infrastructure_suspect", markdown)
        self.assertIn("## Fill repeats", markdown)
        self.assertIn("(split across sessions)", markdown)
        self.assertNotIn("config.yaml", markdown)
        json.dumps(matrix, allow_nan=False)

    def test_runner_infrastructure_failure_and_missing_summary(self):
        run = self.root / "run-01"
        matrix_job(run, task="A", repeat=1, condition="ctx_candidate_packet", view="candidate_packet",
                   job_extra={"exit_code": 3, "infrastructure_failure": {"value": True, "reasons": ["exit_code"]}})
        matrix_job(run, task="A", repeat=1, condition="ctx_full_history", view="full_history", summary=False)
        attempts = {a["condition"]: a["infrastructure"] for a in A.analyze_matrix([run])["attempts"]}
        self.assertEqual(attempts["ctx_candidate_packet"]["error_reasons"],
                         ["job:exit_code", "runner_exit_code_nonzero"])
        self.assertEqual(attempts["ctx_full_history"]["error_reasons"], ["trial_summary_missing"])

    def test_cli_attempt_matrix_overwrite_permissions_and_refusal(self):
        self._runs()
        out, md = Path(self.tmp.name) / "out.json", Path(self.tmp.name) / "out.md"
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(A.main(["attempt", str(self.root / "run_static" / "D16_D9"), "--k", "2"]), 0)
        self.assertEqual(json.loads(stdout.getvalue())["k"], 2)
        self.assertEqual(A.main(["matrix", str(self.root), "--output", str(out), "--markdown", str(md)]), 0)
        self.assertEqual(json.loads(out.read_text())["attempt_count"], 4)
        self.assertIn("| identity |", md.read_text())
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(A.main(["matrix", str(self.root), "--output", str(out)]), 2)
        self.assertIn("--overwrite", err.getvalue())
        # F7: an existing 0644 file becomes 0600 on --overwrite.
        out.chmod(0o644)
        self.assertEqual(A.main(["matrix", str(self.root), "--output", str(out), "--overwrite"]), 0)
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        # F7: never write through a symlink or into a hard-linked inode.
        target = Path(self.tmp.name) / "elsewhere.json"
        target.write_text("keep")
        link = Path(self.tmp.name) / "link.json"
        link.symlink_to(target)
        hard = Path(self.tmp.name) / "hard.json"
        os.link(target, hard)
        for path in (link, hard):
            with redirect_stderr(io.StringIO()) as err:
                self.assertEqual(A.main(["matrix", str(self.root), "--output", str(path), "--overwrite"]), 2)
            self.assertIn("refusing unsafe output path", err.getvalue())
        self.assertEqual(target.read_text(), "keep")
        (self.root / "run_full" / "model-profile.json").write_text(json.dumps(
            {"FUSION_MODEL_VARIANT": "alternate_profile"}))
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(A.main(["matrix", str(self.root), "--output", str(out), "--overwrite"]), 2)
        self.assertIn("refusing to aggregate", err.getvalue())
        self.assertEqual(A.main(["matrix", str(self.root), "--allow-mixed", "--output", str(out),
                                 "--overwrite"]), 0)

    def test_module_entry_points_run_offline(self):
        self._runs()
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        attempt = subprocess.run([sys.executable, "-B", "-m", "collective_context.analysis", "attempt",
                                  str(self.root / "run_static" / "D16_D9")], cwd=ROOT, env=env,
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(attempt.returncode, 0, attempt.stderr)
        self.assertEqual(json.loads(attempt.stdout)["schema_version"], A.ATTEMPT_SCHEMA)
        self.assertNotIn("RuntimeWarning", attempt.stderr)
        matrix = subprocess.run([sys.executable, "-B", "-m", "collective_context", "matrix", str(self.root)],
                                cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(matrix.returncode, 0, matrix.stderr)
        self.assertEqual(json.loads(matrix.stdout)["attempt_count"], 4)
        rebuild = subprocess.run([sys.executable, "-B", "-m", "collective_context", "reconstruct",
                                  str(self.root / "run_static" / "D16_D9")], cwd=ROOT, env=env,
                                 capture_output=True, text=True, timeout=120)
        self.assertEqual(rebuild.returncode, 0, rebuild.stderr)
        self.assertEqual(json.loads(rebuild.stdout)["schema_version"], A.RECONSTRUCT_SCHEMA)

    def test_run_directory_lookup_stays_inside_the_analysed_root(self):
        self._runs()
        # An attempt passed as its own root still uses its run directory (its parent).
        single = A.analyze_matrix([self.root / "run_static" / "D16_D9"])
        self.assertEqual(single["attempts"][0]["run_dir"], str(self.root / "run_static"))
        # A profile above the analysed root is never picked up.
        nested = self.root / "deep" / "inner"
        standard_attempt(nested, "D16_D9")
        _save(self.root / "deep" / "model-profile.json", {"FUSION_MODEL_VARIANT": "alternate_profile"})
        inner = A.analyze_matrix([nested])
        self.assertIsNone(inner["attempts"][0]["run_dir"])
        self.assertIsNone(inner["attempts"][0]["model_identity"]["profile_fields"])

    def test_discovery_skips_verifier_and_job_results(self):
        self._runs()
        attempts = A.discover_attempts(self.root)
        self.assertEqual(len(attempts), 4)
        _save(self.root / "run_static" / "D16_D9" / "verifier" / "result.json", {"status": "pass", "reward": 1})
        _save(self.root / "stray" / "verifier" / "result.json", {"status": "pass", "reward": 1})
        _save(self.root / "job" / "result.json", {"schema_version": JOB_SCHEMA, "job_id": "job", "final": True})
        self.assertEqual(A.discover_attempts(self.root), attempts)


class ReconstructTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rebuilds_three_views_at_each_consult_and_checks_the_capture(self):
        attempt = standard_attempt(self.root)
        result = A.reconstruct_attempt(attempt, requests=[3])
        self.assertEqual(result["model_calls"], 0)
        self.assertEqual([c["request_index"] for c in result["consults"]], [2, 3, 5])
        first = result["consults"][0]
        self.assertEqual((first["source"], first["trigger_class"], first["task_request_index"]),
                         ("expert_io", "forced_point", 2))
        self.assertEqual(set(first["views"]), set(VIEW_MODES))
        for mode in VIEW_MODES:
            self.assertIsNone(first["views"][mode]["error"])
            self.assertEqual(set(first["views"][mode]["actors"]), {"D16", "D9"})
        self.assertEqual(set(first["overlap_between_views"]["D16"]),
                         {"candidate_packet|full_history", "candidate_packet|static_shards",
                          "full_history|static_shards"})
        self.assertEqual(set(first["overlap_between_experts"]), set(VIEW_MODES))
        self.assertEqual(first["overlap_between_experts"]["candidate_packet"]["jaccard"], 1.0)
        # The captured packets are reproduced byte for byte from the request history.
        for consult in (result["consults"][0], result["consults"][2]):
            check = consult["capture_check"]
            self.assertIsNone(check["error"])
            self.assertEqual({a: v["matches_capture"] for a, v in check["actors"].items()}, {"D16": True, "D9": True})
        self.assertEqual(result["consults"][2]["capture_check"]["captured_mode"], "static_shards")
        self.assertEqual(result["consults"][1]["source"], "explicit_request")
        self.assertIsNone(result["consults"][1]["capture_check"])
        json.dumps(result, allow_nan=False)

    def test_trace_only_attempt_and_cli_output_permissions(self):
        attempt = standard_attempt(self.root, expert_io=False)
        result = A.reconstruct_attempt(attempt)
        self.assertEqual([(c["request_index"], c["source"]) for c in result["consults"]],
                         [(2, "gateway_trace"), (5, "gateway_trace")])
        out = self.root / "rebuild.json"
        budgets = self.root / "budgets.json"
        budgets.write_text(json.dumps({"full_history": {"max_chars": 2000}}))
        self.assertEqual(A.main(["reconstruct", str(attempt), "--request", "4", "--budgets", str(budgets),
                                 "--output", str(out)]), 0)
        data = json.loads(out.read_text())
        self.assertEqual(data["budgets_source"], "--budgets")
        self.assertEqual(data["budgets_used"]["full_history"]["max_chars"], 2000)
        self.assertEqual([c["request_index"] for c in data["consults"]], [2, 4, 5])
        self.assertEqual(out.stat().st_mode & 0o777, 0o600)
        budgets.write_text(json.dumps({"no_such_view": {}}))
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(A.main(["reconstruct", str(attempt), "--budgets", str(budgets)]), 2)
        self.assertIn("budget", err.getvalue())


if __name__ == "__main__":
    unittest.main()
