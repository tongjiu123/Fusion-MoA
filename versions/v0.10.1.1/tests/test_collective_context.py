"""Offline checks for the v0.10.1.1 Evidence Ledger, static shards and expert views.

    .venv/bin/python -m unittest discover -s tests -p test_collective_context.py -v
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from collective_context import (  # noqa: E402
    DEFAULT_BUDGETS, DEFAULT_VIEW_MODE, PACKET_FORMATS, VIEW_MODES, build_expert_views, build_ledger,
    build_shards, classify_action, normalize_budgets, normalize_mode,
)
from collective_context.ledger import shell_surface  # noqa: E402
from collective_context.views import _size  # noqa: E402
from v0948_next.proposal_review import independent_packet  # noqa: E402


def bash_history(commands, *, results=None, ids=None):
    """One Bash call per command, each answered; ids default to t0, t1, ..."""
    messages = [{"role": "user", "content": "task"}]
    for i, command in enumerate(commands):
        call_id = ids[i] if ids else f"t{i}"
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": "Bash", "arguments": json.dumps({"command": command})}}]})
        messages.append({"role": "tool", "tool_call_id": call_id,
                         "content": results[i] if results else "ok"})
    return messages


def classes(command):
    return classify_action("Bash", command)


# Read-only commands the v1 heuristic labelled "modify" (review findings F1/F4 and
# analysis F1, plus archived v0.9.4.8 examples).
READ_ONLY = [
    "git merge-base main feature",
    "git fsck --lost-found; git reflog --all; git stash list",
    "git stash show -p stash@{0}",
    "git tag", "git tag -l 'v*'", "git tag --contains HEAD",
    "git branch", "git branch -a", "git branch -vv", "git branch --show-current", "git branch 2>/dev/null",
    "git reflog --all", "git config --get user.email", "git log --oneline origin/main",
    "python3 -c \"for k, v in d.items(): print(k, '->', v)\"",
    "grep -n \"->\" src/x.c", "echo a => b",
    "awk '$1 > 5' data.txt", "awk -F, '$3 >= 10 {print $1}' data.csv",
    "python3 - <<'EOF'\nimport struct\nd = open('/app/main.db-wal','rb').read()\n"
    "magic, ver = struct.unpack('>8I', d[:32])[:2]\nprint(len(d) > 3, ver >= 1)\nEOF",
    "python3 -c \"import struct; print(struct.unpack('>I', b'abcd'))\"",
    "python3 -c \"import json; json.load(open('/app/x.json'))\"",
    "sqlite3 /app/main.db \"select * from items where id > 5;\"",
    "cat /proc/cpuinfo 2>/dev/null; ls /opt 2>&1 | head",
    "[[ $a > $b ]] && echo bigger", "echo $(( 3 > 2 ))", "ls # > comment.txt", "echo \\> literal",
    "grep -rn 'DELETE FROM' /app/src", "cat <<<\"$x\" | wc -l",
]
WRITES = [
    "git stash", "git stash pop", "git tag v1.0", "git tag -a v1 -m 'release'", "git tag -d v1",
    "git branch feature", "git branch -D old", "git reflog expire --expire=now --all",
    "git commit -m 'x'", "git merge feature", "git config user.email 'a@b.c'",
    "git -C /srv/repo.git config --bool core.bare true",
    "echo hi > /app/out.txt", "echo hi >> /app/log.txt", "cmd 2>&1 | tee /tmp/log", "sed -i 's/a/b/' /app/m.c",
    "cat > /app/x.py <<'EOF'\nprint(1 > 0)\nEOF", "pip install numpy 2>/dev/null | tail -1",
    "python3 -c \"import json; json.dump(rows, open('/app/recovered.json','w'))\"",
    "python3 - <<'EOF'\nopen('/app/out.bin', 'wb').write(b'x')\nEOF",
    "sqlite3 /tmp/t.db \"CREATE TABLE t(x)\"", "find . -name '*.pyc' -exec rm {} +",
]
VERIFY = [
    "make", "make -j4 test", "cmake --build build", "gcc -O2 -o solver solver.c", "g++ -o a a.cpp",
    "clang -c x.c", "cc -o x x.c", "cargo build --release", "cargo run", "cargo test", "go build ./...",
    "go run main.go", "go test ./...", "npm test", "npm run build", "pytest -q", "python -m pytest -q",
    "python3 -m unittest discover", "python3 /app/solve.py", "python setup.py build_ext --inplace",
    "node /app/server.js", "bash /app/run.sh", "sh tests/test.sh", "./a.out", "cd /app && ./configure",
    "timeout 60 python3 run.py",
]
NOT_VERIFY = ["which make gcc cmake", "ls ./src", "python3 -c 'print(1)'", "python3 - <<'EOF'\nprint(1)\nEOF",
              "cat Makefile", "grep -rn pytest /app"]


def _call(i, name, args):
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def conversation(steps, *, parallel_last=False, unanswered_last=False):
    raw = [{"role": "system", "content": "harness system"},
           {"role": "user", "content": "Remove the leaked token from config.yaml; keep tests green."}]
    messages = list(raw)
    for i, (name, args, result) in enumerate(steps):
        messages.append({"role": "assistant", "content": f"plan {i}", "tool_calls": [_call(i, name, args)]})
        messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": result})
    if parallel_last:
        calls = [_call(90, "Read", {"file_path": "/app/a.py"}), _call(91, "Bash", {"command": "pytest -q"})]
        messages.append({"role": "assistant", "content": "", "tool_calls": calls})
        messages.append({"role": "tool", "tool_call_id": "call_90", "content": "print('a')"})
        messages.append({"role": "tool", "tool_call_id": "call_91", "content": "1 failed, 2 passed"})
    if unanswered_last:
        messages.append({"role": "assistant", "content": "", "tool_calls": [_call(99, "Bash", {"command": "rm -rf /app"})]})
    # The client resends its full history; executor context equals it unless compacted.
    messages.append({"role": "user", "content": "Also do not touch run.py."})
    return messages, list(messages)


STEPS = [
    ("Bash", {"command": "ls -la /app && git status"}, "config.yaml\nrun.py\nOn branch master"),
    ("Read", {"file_path": "/app/config.yaml"}, "token: abc123\nname: demo"),
    ("Bash", {"command": "git reflog expire --expire=always --all"}, "error: unknown option `expire=always'"),
    ("Edit", {"file_path": "/app/config.yaml", "old_string": "abc123", "new_string": "<redacted>"},
     "The file /app/config.yaml has been updated."),
    ("Bash", {"command": "cd /app && python -m pytest -q"}, "2 passed in 0.10s"),
]


class LedgerTests(unittest.TestCase):
    def test_units_follow_real_history_only(self):
        messages, raw = conversation(STEPS, unanswered_last=True)
        ledger = build_ledger(messages, raw)
        self.assertEqual([u.ref for u in ledger.requirements], ["user:1", f"user:{len(raw) - 1}"])
        self.assertEqual([u.ref for u in ledger.exchanges], [f"tool:call_{i}" for i in range(5)])
        # An unexecuted proposal (call_99) is never evidence.
        self.assertNotIn("tool:call_99", ledger.by_ref)
        self.assertEqual(ledger.latest_batch_refs, ("tool:call_4",))
        self.assertTrue(ledger.by_ref["tool:call_2"].error_signal)
        self.assertFalse(ledger.by_ref["tool:call_4"].error_signal)
        self.assertEqual(ledger.modified_paths(), ("/app/config.yaml",))

    def test_parallel_batch_and_unmatched_results(self):
        messages, raw = conversation(STEPS, parallel_last=True)
        ghost = messages + [{"role": "tool", "tool_call_id": "ghost", "content": "orphan"}]
        ledger = build_ledger(ghost, ghost)
        self.assertEqual(ledger.unmatched_tool_results, 1)
        self.assertEqual(ledger.latest_batch_refs, ("tool:ghost",))
        ledger = build_ledger(messages, raw)
        self.assertEqual(ledger.latest_batch_refs, ("tool:call_90", "tool:call_91"))

    def test_content_parts_and_classes(self):
        self.assertEqual(classify_action("Edit", "/x.py"), frozenset({"modify"}))
        self.assertEqual(classify_action("Grep", "token"), frozenset({"inspect"}))
        self.assertIn("verify", classify_action("Bash", "cd /app && pytest -q"))
        self.assertIn("modify", classify_action("Bash", "echo hi > out.txt"))
        self.assertEqual(classify_action("Bash", "cat a.txt 2>/dev/null"), frozenset({"inspect"}))
        self.assertEqual(classify_action("Bash", "python3 -c \"print(1e-3 > 1e-9)\""), frozenset({"inspect"}))
        self.assertIn("environment", classify_action("Bash", "python3 --version"))
        messages, raw = conversation(STEPS[:1])
        messages[-2]["content"] = [{"type": "text", "text": "line one"}, {"type": "text", "text": "line two"}]
        unit = build_ledger(messages, raw).exchanges[0]
        self.assertEqual(unit.first_line, "line one")
        self.assertEqual(unit.result_chars, len("line one\nline two"))


class ShellClassifierRegressionTests(unittest.TestCase):
    """Every reviewer example: classes come from the shell surface, not program text."""

    def test_read_only_commands_are_not_modify(self):
        for command in READ_ONLY:
            with self.subTest(command=command):
                self.assertNotIn("modify", classes(command))

    def test_actual_writes_stay_modify(self):
        for command in WRITES:
            with self.subTest(command=command):
                self.assertIn("modify", classes(command))

    def test_verify_covers_build_run_and_check_commands(self):
        for command in VERIFY:
            with self.subTest(command=command):
                self.assertIn("verify", classes(command))
        for command in NOT_VERIFY:
            with self.subTest(command=command):
                self.assertNotIn("verify", classes(command))
        self.assertEqual(classes("which make gcc cmake"), frozenset({"environment"}))

    def test_modify_keeps_precedence_over_verify_for_real_writes(self):
        for command in ("gcc -o /app/x x.c && ./x > /app/out.txt",
                        "cat > /app/x.py <<'EOF'\nprint(1)\nEOF\npython3 /app/x.py",
                        "make && make install"):
            with self.subTest(command=command):
                self.assertTrue({"modify", "verify"} <= classes(command))
        ledger = build_ledger(*(2 * [bash_history(["cat > /app/x.py <<'EOF'\nx = 1\nEOF\npython3 /app/x.py",
                                                    "ls /tmp"])]))
        cards = build_shards(ledger)
        self.assertIn("tool:t0", cards["implementation"].evidence_refs)
        self.assertNotIn("tool:t0", cards["exploration"].evidence_refs)

    def test_heredoc_quotes_comments_and_tests_leave_the_surface(self):
        for command, surface, body in (
                ("python3 - <<'EOF'\nx = a > b\nEOF\necho done", "python3 - <<HEREDOC\necho done", "x = a > b"),
                ('cat <<"END" > /app/c.txt\nv > 1\nEND', "cat <<HEREDOC > /app/c.txt\n", "v > 1"),
                ("cat <<-EOF\n\tbody > x\n\tEOF\nls", "cat <<HEREDOC\nls", "\tbody > x"),
                ("cat <<EOF\nunterminated > x", "cat <<HEREDOC\n", "unterminated > x"),
                ("awk '$1 > 5' f.txt", "awk '' f.txt", "$1 > 5"),
                ('echo "it\'s > here" # done > x', "echo '' ", "it's > here")):
            with self.subTest(command=command):
                parsed = shell_surface(command)
                self.assertEqual(parsed.surface, surface)
                self.assertIn(body, parsed.bodies)
        # A quoted single path word stays visible as an argument; a sed script does not.
        self.assertEqual(shell_surface('cat "/app/my.py"').surface, "cat /app/my.py")
        self.assertEqual(shell_surface("sed -i 's/cmul/x/' f.c").surface, "sed -i '' f.c")

    def test_paths_ignore_devices_kernel_interpreters_program_text_and_bare_words(self):
        unit = lambda c: build_ledger(*(2 * [bash_history([c])])).exchanges[0]  # noqa: E731
        cases = {
            "pip install numpy 2>/dev/null | tail -1": (),
            "cat /proc/cpuinfo /dev/stdin; /bin/bash -c 'ls'; /usr/bin/env python3 x.py": ("x.py",),
            "sed -i 's/cmul/x/' /app/m.c": ("/app/m.c",),
            "cp -r cython/python /app/build/": ("/app/build",),
            "git log origin/main -- src/app.py": ("src/app.py",),
            "python3 - <<'EOF'\n#!/bin/bash\nimport math.h\nd = open('/app/main.db-wal','rb').read()\nEOF":
                ("/app/main.db-wal",),
            "curl -s http://example.invalid/a/b.json > /tmp/b.json": ("/tmp/b.json",),
        }
        for command, expected in cases.items():
            with self.subTest(command=command):
                self.assertEqual(unit(command).paths, expected)

    def test_dev_null_never_routes_inspections_into_implementation(self):
        # The gateway review's repro: one install with 2>/dev/null plus three inspections.
        commands = ["pip install numpy 2>/dev/null | tail -1",
                    "ls /opt/data 2>/dev/null; cat /etc/hosts 2>/dev/null",
                    "python3 -c \"import numpy as np; print(np.abs(1e-3) > 1e-9)\"",
                    "grep -rn TODO /app/src 2>/dev/null | head"]
        ledger = build_ledger(*(2 * [bash_history(commands)]))
        self.assertEqual(ledger.modified_paths(), ())
        self.assertEqual([sorted(u.action_classes) for u in ledger.exchanges],
                         [["modify"], ["inspect"], ["inspect"], ["inspect"]])
        cards = build_shards(ledger)
        self.assertEqual(cards["implementation"].evidence_refs, ["tool:t0"])
        self.assertEqual(cards["exploration"].evidence_refs, ["tool:t1", "tool:t2", "tool:t3"])
        self.assertEqual(cards["state_constraint"].evidence_refs, ["user:0"])

    def test_modified_paths_are_write_targets_not_inputs(self):
        cases = {
            "bash analyze.sh /app/sequences.fasta > /tmp/seqs.sh": ("/tmp/seqs.sh",),
            "cp -p /app/main.db /app/main.db-wal /app/backup/": ("/app/backup",),
            "cd /tmp && cp /app/mystery ref/": (),
            "cmp -s /app/main.db /app/backup/main.db && echo same; rm -rf /tmp/ref": ("/tmp/ref",),
            "sqlite3 /app/main.db 'select * from t' > /tmp/rows.txt": ("/tmp/rows.txt",),
            "sqlite3 /tmp/r.db 'CREATE TABLE t(x)'": ("/tmp/r.db",),
            "dd if=/app/in.bin of=/app/out.bin bs=1": ("/app/out.bin",),
            "python3 - <<'EOF'\nd = open('/app/in.wal','rb').read()\nopen('/app/out.wal','wb').write(d)\nEOF":
                ("/app/out.wal",),
            "python3 -c \"from pathlib import Path; Path('/app/x.txt').write_text('1')\"": ("/app/x.txt",),
            "sed -i 's/a/b/' /app/m.c /app/n.c": ("/app/m.c", "/app/n.c"),
            "pip install numpy 2>/dev/null": (),
        }
        for command, expected in cases.items():
            with self.subTest(command=command):
                messages = bash_history([command])
                ledger = build_ledger(messages, messages)
                self.assertIn("modify", ledger.exchanges[0].action_classes)
                self.assertEqual(ledger.modified_paths(), expected)
        edit = conversation(STEPS)[0]
        self.assertEqual(build_ledger(edit, edit).modified_paths(), ("/app/config.yaml",))

    def test_read_only_wal_parsing_heredocs_stay_with_exploration(self):
        # db-wal-recovery shape: struct formats and comparisons in read-only scripts.
        script = ("python3 - <<'EOF'\nimport struct\nd = open('/app/main.db-wal','rb').read()\n"
                  "for off in range(32, len(d), 4120):\n    if struct.unpack('>I', d[off:off+4])[0] > 0:\n"
                  "        print(off, '->', d[off+24:off+40])\nEOF")
        write = "python3 -c \"import json; json.dump([], open('/app/recovered.json','w'))\""
        ledger = build_ledger(*(2 * [bash_history([script, script, write])]))
        self.assertEqual([sorted(u.action_classes) for u in ledger.exchanges],
                         [["inspect"], ["inspect"], ["modify"]])
        self.assertEqual(ledger.modified_paths(), ("/app/recovered.json",))
        cards = build_shards(ledger)
        self.assertEqual(cards["exploration"].evidence_refs, ["tool:t0", "tool:t1"])
        self.assertEqual(cards["implementation"].evidence_refs, ["tool:t2"])


class EvidenceRefTests(unittest.TestCase):
    def test_unique_ids_keep_stable_refs_and_duplicates_are_disambiguated(self):
        messages = bash_history(["echo 0", "echo 1", "echo 2"], ids=["call_0", "call_0", "call_0"])
        ledger = build_ledger(messages, messages)
        self.assertEqual([u.ref for u in ledger.exchanges], ["tool:call_0", "tool:call_0#2", "tool:call_0#3"])
        self.assertEqual(ledger.duplicate_call_ids, 2)
        self.assertEqual(ledger.latest_batch_refs, ("tool:call_0#3",))
        views = build_expert_views("full_history", messages, messages, baseline_packet=independent_packet)
        packet = views.context_by_actor["D16"]
        # Older exchanges with a repeated id no longer vanish from the window.
        self.assertEqual([e["evidence_ref"] for e in packet["completed_tool_exchanges"]],
                         ["tool:call_0", "tool:call_0#2"])
        self.assertEqual(packet["omitted_exchange_refs"], [])
        self.assertEqual(views.meta["latest_batch_refs"], ["tool:call_0#3"])
        self.assertEqual(views.meta["actors"]["D16"]["raw_refs"],
                         ["user:0", "tool:call_0", "tool:call_0#2", "tool:call_0#3"])
        unique = bash_history(["ls", "pwd"])
        self.assertEqual([u.ref for u in build_ledger(unique, unique).exchanges], ["tool:t0", "tool:t1"])

    def test_latest_result_without_call_id_is_not_shown_twice(self):
        messages = [{"role": "user", "content": "task"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "B1", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]},
                    {"role": "tool", "content": "a b"}]
        for mode in ("full_history", "static_shards", "candidate_packet"):
            with self.subTest(mode=mode):
                views = build_expert_views(mode, messages, messages, baseline_packet=independent_packet)
                self.assertEqual(views.meta["latest_batch_refs"], ["tool@2"])
                packet = views.context_by_actor["D16"]
                shown = [e["evidence_ref"] for e in packet.get("completed_tool_exchanges", [])
                         + packet.get("shard_evidence_excerpts", [])]
                self.assertNotIn("tool@2", shown)
                self.assertEqual(len(packet["recent_completed_tool_exchanges"]), 1)

    def test_latest_refs_follow_the_baseline_batch_after_compact(self):
        messages, raw = conversation(STEPS, parallel_last=True)
        compacted = [messages[0], messages[1], {"role": "system", "content": "[MOA context compact] ..."}] + messages[-4:]
        views = build_expert_views("full_history", compacted, raw, baseline_packet=independent_packet)
        self.assertEqual(views.meta["latest_batch_refs"], ["tool:call_90", "tool:call_91"])
        refs = [e["evidence_ref"] for e in views.context_by_actor["D16"]["completed_tool_exchanges"]]
        self.assertEqual(refs, [f"tool:call_{i}" for i in range(5)])


class ShardTests(unittest.TestCase):
    def test_static_assignment(self):
        messages, raw = conversation(STEPS)
        cards = build_shards(build_ledger(messages, raw))
        impl = cards["implementation"].evidence_refs
        expl = cards["exploration"].evidence_refs
        state = cards["state_constraint"].evidence_refs
        self.assertIn("tool:call_1", impl)  # read of a later-modified path
        self.assertIn("tool:call_3", impl)
        self.assertIn("tool:call_4", impl)
        self.assertIn("tool:call_0", expl)
        self.assertIn("tool:call_2", expl)  # error-signal attempt is an explored route
        self.assertEqual(state[:2], ["user:1", f"user:{len(raw) - 1}"])
        self.assertIn("tool:call_4", state)  # latest check result
        self.assertTrue(all(c["status"] in {"observed", "requirement"}
                            for card in cards.values() for c in card.observations))
        again = build_shards(build_ledger(messages, raw))
        self.assertEqual(cards["implementation"].version, again["implementation"].version)


class ViewTests(unittest.TestCase):
    def test_default_is_byte_identical_to_v01001_candidate_packet(self):
        for kwargs in ({}, {"parallel_last": True}, {"unanswered_last": True}):
            messages, raw = conversation(STEPS, **kwargs)
            views = build_expert_views(None, messages, raw, baseline_packet=independent_packet)
            self.assertEqual(views.mode, DEFAULT_VIEW_MODE)
            expected = json.dumps(independent_packet(messages, raw), ensure_ascii=False,
                                  separators=(",", ":"), allow_nan=False)
            for actor in ("D16", "D9"):
                got = json.dumps(views.context_by_actor[actor], ensure_ascii=False,
                                 separators=(",", ":"), allow_nan=False)
                self.assertEqual(got, expected)

    def test_no_history_still_valid(self):
        raw = [{"role": "user", "content": "hello"}]
        for mode in VIEW_MODES:
            views = build_expert_views(mode, list(raw), raw, baseline_packet=independent_packet)
            self.assertEqual(set(views.context_by_actor), {"D16", "D9"})
            json.dumps(views.context_by_actor, allow_nan=False)

    def test_every_mode_keeps_latest_batch_verbatim_and_no_assistant_prose(self):
        messages, raw = conversation(STEPS, parallel_last=True)
        latest = independent_packet(messages, raw)["recent_completed_tool_exchanges"]
        for mode in VIEW_MODES:
            views = build_expert_views(mode, messages, raw, baseline_packet=independent_packet)
            for actor, packet in views.context_by_actor.items():
                self.assertEqual(packet["recent_completed_tool_exchanges"], latest)
                dumped = json.dumps(packet)
                self.assertNotIn("plan 3", dumped)  # assistant prose never enters a view
                self.assertEqual(packet["user_requirements"], independent_packet(messages, raw)["user_requirements"])

    def test_full_history_budget_drops_oldest_and_lists_omissions(self):
        steps = [("Bash", {"command": f"cat file{i}.txt"}, "x" * 9000) for i in range(12)]
        messages, raw = conversation(steps)
        views = build_expert_views("full_history", messages, raw,
                                   budgets={"full_history": {"max_chars": 20000, "max_result_chars": 6000,
                                                             "max_lines_per_shard": 0}})
        packet = views.context_by_actor["D16"]
        kept = [e["evidence_ref"] for e in packet["completed_tool_exchanges"]]
        self.assertTrue(kept)
        self.assertEqual(kept, sorted(kept, key=lambda r: int(r.split("_")[1])))
        self.assertIn("tool:call_0", packet["omitted_exchange_refs"])
        # Omissions are exactly the oldest prefix; kept is the contiguous newest suffix.
        older = [f"tool:call_{i}" for i in range(11)]
        self.assertEqual(packet["omitted_exchange_refs"] + kept, older)
        self.assertNotIn("tool:call_11", kept)  # latest batch lives in recent_completed_tool_exchanges
        self.assertEqual(set(packet["truncated_exchange_refs"]), set(kept))
        self.assertEqual(len(packet["recent_completed_tool_exchanges"][0]["result"]["content"]), 9000)
        self.assertNotEqual(views.meta["view_version"],
                            build_expert_views("full_history", messages, raw).meta["view_version"])
        meta = views.meta["actors"]["D16"]
        self.assertEqual(meta["omitted_refs"], packet["omitted_exchange_refs"])

    def test_full_history_is_a_budgeted_recent_window_with_truncated_arguments(self):
        # Gateway review R1 / design review t_fullhist: a large recent Write is kept
        # (arguments truncated) instead of being skipped in favour of older exchanges.
        steps = [("Bash", {"command": f"ls /app/dir{i}"}, f"file{i}.txt") for i in range(10)]
        steps.append(("Write", {"file_path": "/app/solver.py", "content": "x = 1\n" * 9000},
                      "File created successfully at: /app/solver.py"))
        steps.append(("Bash", {"command": "python /app/solver.py"}, "Traceback (most recent call last):\nValueError"))
        steps.append(("Bash", {"command": "ls"}, "solver.py"))  # latest batch
        messages, raw = conversation(steps)
        views = build_expert_views("full_history", messages, raw, baseline_packet=independent_packet)
        packet = views.context_by_actor["D16"]
        kept = [e["evidence_ref"] for e in packet["completed_tool_exchanges"]]
        self.assertEqual(kept, [f"tool:call_{i}" for i in range(12)])
        self.assertEqual(packet["omitted_exchange_refs"], [])
        self.assertEqual(packet["truncated_exchange_refs"], ["tool:call_10"])
        write = packet["completed_tool_exchanges"][10]["call"]["function"]["arguments"]
        self.assertIn("chars omitted by expert view", write)
        self.assertLess(len(write), 4000 + 200)
        self.assertIn("budgeted recent window of returned tool exchanges", packet["packet_format"])
        self.assertIn("budgeted recent window", packet["scope"])
        # Unequal sizes under a tight budget: the window stops at the first exchange
        # that does not fit; no older (smaller) exchange is kept behind it.
        steps = [("Bash", {"command": f"cat small{i}.txt"}, "s") for i in range(5)]
        steps.append(("Bash", {"command": "cat big.txt"}, "B" * 3000))
        steps += [("Bash", {"command": f"cat recent{i}.txt"}, "r") for i in range(2)]
        steps.append(("Bash", {"command": "ls"}, "latest"))
        messages, raw = conversation(steps)
        tight = {"full_history": {"max_chars": 1200, "max_result_chars": 4000}}
        packet = build_expert_views("full_history", messages, raw, budgets=tight,
                                    baseline_packet=independent_packet).context_by_actor["D16"]
        self.assertEqual([e["evidence_ref"] for e in packet["completed_tool_exchanges"]],
                         ["tool:call_6", "tool:call_7"])
        self.assertEqual(packet["omitted_exchange_refs"], [f"tool:call_{i}" for i in range(6)])

    def test_equal_default_budgets_and_positive_shard_line_cap(self):
        self.assertEqual(DEFAULT_BUDGETS["full_history"],
                         {"max_chars": 24000, "max_result_chars": 4000, "max_lines_per_shard": 0})
        self.assertEqual(DEFAULT_BUDGETS["static_shards"],
                         {"max_chars": 24000, "max_result_chars": 4000, "max_lines_per_shard": 40})
        for value in ({"static_shards": {"max_lines_per_shard": 0}},):
            with self.assertRaises(ValueError):
                normalize_budgets(value)
        self.assertEqual(normalize_budgets({"full_history": {"max_lines_per_shard": 0}}), DEFAULT_BUDGETS)
        self.assertIn("budgeted recent window of returned tool exchanges", PACKET_FORMATS["full_history"])
        self.assertIn("evidence_class labels are lexical hints", PACKET_FORMATS["static_shards"])

    def test_static_shard_claims_are_capped_by_the_character_budget(self):
        # Gateway review R2: 80 long error exchanges; cards used to exceed max_chars unchecked.
        commands = [f"cd /app && sed -i 's/a{i}/b{i}/' /app/src/module_{i}.py && python - <<'EOF'\n"
                    + "y" * 400 + "\nEOF" for i in range(80)] + ["ls"]
        results = ["error: " + "z" * 600 + f"\nline {i}" for i in range(80)] + ["ok"]
        messages = bash_history(commands, results=results)
        for budget in (24000, 6000):
            for actor in ("D16", "D9"):
                with self.subTest(budget=budget, actor=actor):
                    views = build_expert_views("static_shards", messages, messages,
                                               budgets={"static_shards": {"max_chars": budget}},
                                               baseline_packet=independent_packet)
                    meta = views.meta["actors"][actor]
                    packet = views.context_by_actor[actor]
                    self.assertLessEqual(meta["evidence_chars"], budget)
                    self.assertLessEqual(sum(_size(card) for card in packet["context_shards"])
                                         + sum(_size(e) for e in packet["shard_evidence_excerpts"]), budget)
                    primary = build_shards(build_ledger(messages, messages))[
                        "implementation" if actor == "D16" else "exploration"]
                    full = [o["ref"] for o in primary.observations if o["status"] == "observed"]
                    claims = packet["context_shards"][0]["claims"]
                    observed = [c["ref"] for c in claims if c["status"] == "observed"]
                    # The newest claims survive, oldest dropped first.
                    self.assertTrue(observed)
                    self.assertEqual(observed, full[len(full) - len(observed):])
                    self.assertEqual(packet["context_shards"][0]["omitted_older_claims"],
                                     len(full) - len(observed))

    def test_static_shards_differ_by_actor_and_cite_refs(self):
        messages, raw = conversation(STEPS)
        views = build_expert_views("static_shards", messages, raw)
        d16, d9 = views.context_by_actor["D16"], views.context_by_actor["D9"]
        self.assertEqual([s["shard_id"] for s in d16["context_shards"]],
                         ["task-local-implementation", "task-local-state_constraint"])
        self.assertEqual([s["shard_id"] for s in d9["context_shards"]],
                         ["task-local-exploration", "task-local-state_constraint"])
        self.assertNotEqual(d16, d9)
        self.assertIn("tool:call_2", [e["evidence_ref"] for e in d9["shard_evidence_excerpts"]])
        self.assertIn("packet_format", d9)
        self.assertEqual(views.meta["shard_version"], "static_shards.v2")

    def test_public_summary_is_content_and_identifier_free(self):
        messages, raw = conversation(STEPS)
        for mode in VIEW_MODES:
            meta = json.dumps(build_expert_views(mode, messages, raw, baseline_packet=independent_packet).public_summary())
            self.assertNotIn("call_", meta)
            self.assertNotIn("abc123", meta)
            self.assertNotIn("Remove the leaked token", meta)
            self.assertNotIn("/app/config.yaml", meta)
            self.assertNotIn("pytest", meta)
        private = build_expert_views("static_shards", messages, raw).meta
        self.assertNotIn("abc123", json.dumps(private))  # refs and counts, never tool output

    def test_view_version_identifies_policy_not_request(self):
        a, raw_a = conversation(STEPS[:2])
        b, raw_b = conversation(STEPS)
        self.assertEqual(build_expert_views("static_shards", a, raw_a).meta["view_version"],
                         build_expert_views("static_shards", b, raw_b).meta["view_version"])

    def test_compacted_executor_context_uses_raw_history_for_older_evidence(self):
        messages, raw = conversation(STEPS)  # client history is the canonical full record
        compacted = [messages[0], messages[1], {"role": "system", "content": "[MOA context compact] ..."}] + messages[-3:]
        views = build_expert_views("full_history", compacted, raw)
        refs = [e["evidence_ref"] for e in views.context_by_actor["D16"]["completed_tool_exchanges"]]
        self.assertEqual(refs, [f"tool:call_{i}" for i in range(4)])
        self.assertEqual(views.context_by_actor["D16"]["recent_completed_tool_exchanges"],
                         independent_packet(compacted, raw)["recent_completed_tool_exchanges"])

    def test_bad_budgets_rejected(self):
        from collective_context import normalize_budgets
        with self.assertRaises(ValueError):
            normalize_budgets({"full_history": {"max_chars": -1}})
        with self.assertRaises(ValueError):
            normalize_budgets({"learned": {}})

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            normalize_mode("learned_allocation")
        self.assertEqual(normalize_mode("static-shards"), "static_shards")


if __name__ == "__main__":
    unittest.main()
