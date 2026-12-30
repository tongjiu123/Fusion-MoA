import contextlib
import datetime as dt
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from cluster.router import remote_engine_prober as prober


ROOT = Path(__file__).resolve().parents[1]
OPS_DIR = ROOT.parent / "ops"
OPS = (OPS_DIR / "ops.sh").read_text(encoding="utf-8")
AGG_SPEC = importlib.util.spec_from_file_location("agg", OPS_DIR / "dashboard" / "agg.py")
agg = importlib.util.module_from_spec(AGG_SPEC)
AGG_SPEC.loader.exec_module(agg)


def shell_functions(source, *names):
    functions = []
    for name in names:
        match = re.search(
            rf"^{re.escape(name)}\(\) (?:\{{\n.*?^\}}|[^\n]+)$",
            source,
            re.MULTILINE | re.DOTALL,
        )
        if match is None:
            raise AssertionError(f"Could not find {name}()")
        functions.append(match.group())
    return "\n".join(functions) + "\n"


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix=".opt2-test-")
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def run_bash(self, source, *args):
        return subprocess.run(
            ["bash", "-c", source, "opt2-test", *args],
            cwd=self.directory,
            env={
                **os.environ,
                "OPT2_PYTHON": sys.executable,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
        )

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def trace(self, name):
        path = self.directory / name
        return path.read_text().splitlines() if path.exists() else []


class ManualDrainTests(WorkspaceTest):
    peer = "node2-a"

    def require_manual_flag(self, running="1"):
        return self.run_bash(
            shell_functions(OPS, "die", "drain_path", "require_manual_flag")
            + """
D=$PWD
prober_state=$2
prober_pids() { [ "$prober_state" = 1 ]; }
python3() {
  "$OPT2_PYTHON" -c '
import sys

def audit(event, args):
    if event == "open" and args[0] == "prober.log":
        print("read prober.log", file=sys.stderr)

sys.addaudithook(audit)
exec(compile(sys.stdin.read(), "<require_manual_flag>", "exec"))
' "${@:2}"
}
require_manual_flag "$1"
""",
            self.peer,
            running,
        )

    def set_flag(self, content):
        (self.directory / f"DRAIN-{self.peer}").write_bytes(content)

    def write_events(self, *events):
        with (self.directory / "prober.log").open("w", encoding="utf-8") as log:
            for event in events:
                if isinstance(event, tuple):
                    action, peer = event
                    record = {"event": action, "peer": peer}
                else:
                    record = {"event": event}
                log.write(json.dumps(record) + "\n")

    def test_absent_drain_never_reads_even_an_existing_log(self):
        self.write_events("start", ("drain", self.peer))
        result = self.require_manual_flag()
        self.assert_success(result)
        self.assertNotIn("read prober.log", result.stderr)

    def test_nonempty_manual_drain_never_reads_legacy_log(self):
        self.write_events("start", ("drain", self.peer))
        for contents in (b"operator", b"prober-auto", b"prober-auto\n" + b"x" * 80):
            with self.subTest(contents=contents):
                self.set_flag(contents)
                result = self.require_manual_flag()
                self.assert_success(result)
                self.assertNotIn("read prober.log", result.stderr)

    def test_exact_sentinel_rejects_with_or_without_running_prober(self):
        self.set_flag(b"prober-auto\n")
        for running in ("0", "1"):
            with self.subTest(running=running):
                result = self.require_manual_flag(running)
                self.assertEqual(result.returncode, 1)
                self.assertIn(self.peer, result.stderr)
                self.assertNotIn("read prober.log", result.stderr)

    def test_empty_drain_with_stopped_prober_never_reads_legacy_log(self):
        self.set_flag(b"")
        self.write_events("start", ("drain", self.peer))
        result = self.require_manual_flag("0")
        self.assert_success(result)
        self.assertNotIn("read prober.log", result.stderr)

    def test_empty_drain_is_manual_with_missing_empty_or_unrelated_history(self):
        self.set_flag(b"")
        self.assert_success(self.require_manual_flag())
        for events in (
            (),
            (("drain", self.peer),),
            ("start", ("drain", "node2-b")),
            ("start", ("drain", self.peer), "start"),
        ):
            with self.subTest(events=events):
                self.write_events(*events)
                self.assert_success(self.require_manual_flag())
        (self.directory / "prober.log").write_text("broken JSON\nnull\n[]\n")
        self.assert_success(self.require_manual_flag())

    def test_latest_peer_event_since_start_determines_legacy_ownership(self):
        self.set_flag(b"")
        for trailing, code in (
            ((), 1),
            ((("undrain", "node2-b"),), 1),
            ((("undrain", self.peer),), 0),
            ((("released", self.peer),), 0),
            ((("released", self.peer), ("drain", self.peer)), 1),
        ):
            with self.subTest(trailing=trailing):
                self.write_events("start", ("drain", self.peer), *trailing)
                self.assertEqual(self.require_manual_flag().returncode, code)


class ProberDrainTests(WorkspaceTest):
    peer = "node2-a"

    def setUp(self):
        super().setUp()
        self.state = prober.Prober(self.directory, {self.peer: ("198.51.100.12", 19410)})
        self.flag = self.directory / ("DRAIN-" + self.peer)
        self.log = io.StringIO()
        redirect = contextlib.redirect_stdout(self.log)
        redirect.__enter__()
        self.addCleanup(redirect.__exit__, None, None, None)

    def step(self, healthy, count):
        for _ in range(count):
            self.state.step({self.peer: healthy})

    def events(self):
        return [json.loads(line) for line in self.log.getvalue().splitlines()]

    def test_drain_is_fsynced_before_atomic_publication(self):
        original_link, original_fsync = os.link, os.fsync
        synced = []

        def fsync(fd):
            synced.append(prober._identity(os.fstat(fd)))
            original_fsync(fd)

        def link(src, dst):
            source = Path(src)
            self.assertEqual(source.parent, self.directory)
            self.assertEqual(Path(dst), self.flag)
            self.assertNotEqual(source, self.flag)
            self.assertFalse(self.flag.exists())
            self.assertEqual(source.read_bytes(), b"prober-auto\n")
            self.assertEqual(synced, [prober._identity(source.stat())])
            original_link(src, dst)
            self.assertEqual(self.flag.read_bytes(), b"prober-auto\n")

        with patch.object(prober.os, "link", side_effect=link), patch.object(prober.os, "fsync", side_effect=fsync):
            self.step(False, prober.FAILS)
        self.assertEqual(list(self.directory.iterdir()), [self.flag])
        self.assertEqual(self.state.mine, {self.peer})
        self.assertEqual(self.state._identities, {self.peer: synced[0]})
        self.assertEqual([entry["event"] for entry in self.events()], ["drain"])

    def test_manual_drain_created_during_publication_is_preserved(self):
        original_link = os.link

        def link(src, dst):
            self.flag.write_bytes(b"operator won the race\n")
            original_link(src, dst)

        with patch.object(prober.os, "link", side_effect=link):
            self.step(False, prober.FAILS)
        self.assertEqual(list(self.directory.iterdir()), [self.flag])
        self.assertEqual(self.flag.read_bytes(), b"operator won the race\n")
        self.assertEqual(self.state.mine, set())
        self.assertEqual(self.state._identities, {})
        self.assertEqual(self.events(), [])

    def test_publication_failure_cleans_up_temporary_file(self):
        with patch.object(prober.os, "link", side_effect=PermissionError("link denied")):
            self.step(False, prober.FAILS)
        self.assertEqual(list(self.directory.iterdir()), [])
        self.assertEqual(self.state.mine, set())
        self.assertEqual(self.state._identities, {})
        event, = self.events()
        self.assertEqual(event["event"], "drain_failed")
        self.assertEqual(event["peer"], self.peer)
        self.assertIn("link denied", event["error"])

    def test_failed_undrain_retains_ownership_and_retries_next_tick(self):
        self.step(False, prober.FAILS)
        owned = self.state._identities[self.peer]
        original_remove = os.remove
        attempts = []

        def remove(path):
            self.assertEqual(Path(path), self.flag)
            self.assertEqual(self.state.mine, {self.peer})
            self.assertEqual(self.state._identities, {self.peer: owned})
            attempts.append(path)
            if len(attempts) == 1:
                raise PermissionError("remove denied")
            original_remove(path)

        with patch.object(prober.os, "remove", side_effect=remove):
            self.step(True, prober.OKS)
            self.assertTrue(self.flag.exists())
            self.assertEqual(self.state.mine, {self.peer})
            self.assertEqual(self.state._identities, {self.peer: owned})
            failed = self.events()[-1]
            self.assertEqual(failed["event"], "undrain_failed")
            self.assertEqual(failed["peer"], self.peer)
            self.assertIn("remove denied", failed["error"])
            self.step(True, 1)
        self.assertEqual(len(attempts), 2)
        self.assertFalse(self.flag.exists())
        self.assertEqual(self.state.mine, set())
        self.assertEqual(self.state._identities, {})
        self.assertEqual([entry["event"] for entry in self.events()], ["drain", "undrain_failed", "undrain"])

    def test_concurrent_deletion_during_remove_counts_as_success(self):
        self.step(False, prober.FAILS)

        def remove(path):
            Path(path).unlink()
            raise FileNotFoundError(path)

        with patch.object(prober.os, "remove", side_effect=remove):
            self.step(True, prober.OKS)
        self.assertFalse(self.flag.exists())
        self.assertEqual(self.state.mine, set())
        self.assertEqual(self.state._identities, {})
        self.assertEqual([entry["event"] for entry in self.events()], ["drain", "undrain"])

    def test_replaced_drain_is_released_without_removing_the_operator_flag(self):
        self.step(False, prober.FAILS)
        replacement = self.directory / "operator-replacement"
        replacement.write_text(prober.PROBER_SENTINEL, encoding="ascii")
        original_check = prober._owned_drain_identity

        def replace_after_first_identity_check(path):
            owned = original_check(path)
            replacement.replace(self.flag)
            return owned

        with patch.object(prober, "_owned_drain_identity", side_effect=replace_after_first_identity_check):
            self.step(True, prober.OKS)
        self.assertEqual(self.flag.read_text(encoding="ascii"), prober.PROBER_SENTINEL)
        self.assertEqual(self.state.mine, set())
        self.assertEqual(self.state._identities, {})
        event = self.events()[-1]
        self.assertEqual(event["event"], "released")
        self.assertEqual(event["peer"], self.peer)
        self.assertEqual(event["upstream"], "198.51.100.12:19410")


class PublicOperationsTests(WorkspaceTest):
    def test_router_inventory_drives_manual_drains_and_dashboard(self):
        config = json.loads((ROOT / "backup_router.template.json").read_text())
        peers = config["fusion"]["peers"][:2]
        config["fusion"]["peers"] = peers
        for name, peer in zip(("east", "west"), peers):
            peer.update(name=name, drain_file=str(self.directory / ("DRAIN-" + name)))
        peers[0]["shim_port"] = 19501
        path = self.directory / "custom topology.json"
        path.write_text(json.dumps(config))
        env = {"FUSION_DEPLOY_DIR": str(self.directory), "FUSION_ROUTER_CONFIG": str(path)}
        with patch.dict(os.environ, env, clear=True):
            topology = agg.discover_topology()
        self.assertEqual({p["name"]: p["shim_port"] for p in topology["peers"]},
                         {"east": 19501, "west": 19401})
        self.assertEqual(len(topology["bridges"]), 1)
        self.assertNotIn(config["api_keys"][0], json.dumps(topology))

        # Simulate the Linux lock and process checks on any Unix test host.
        def operate(action, name):
            with patch.dict(os.environ, env):
                return self.run_bash('flock() { return 0; }\npgrep() { return 1; }\n'
                                     'export FUSION_PYTHON="$OPT2_PYTHON"\n' + OPS,
                                     action, name)

        self.assert_success(operate("drain", "east"))
        self.assertTrue((self.directory / "DRAIN-east").is_file())
        self.assertNotEqual(operate("drain", "west").returncode, 0)
        self.assertNotEqual(operate("drain", "node1-a").returncode, 0)
        self.assert_success(operate("undrain", "east"))
        self.assertFalse(list(self.directory.glob("DRAIN-*")))

    def test_logrotate_owners_paths_and_retention(self):
        def stanzas(name):
            raw = (OPS_DIR / "logrotate" / (name + ".template")).read_text()
            config = re.sub(r"^\s*#.*$", "", raw, flags=re.MULTILINE)
            return [(set(paths.split()), {s.strip() for s in lines.splitlines() if s.strip()})
                    for paths, lines in re.findall(r"([^{}]+)\{([^{}]+)\}", config)]

        common = {"copytruncate", "compress", "delaycompress", "missingok", "notifempty"}
        daily = {"daily", "maxsize 200M", "rotate 7"} | common
        weekly = {"weekly", "maxsize 500M", "rotate 4"} | common
        logs = ["shim-*.log", "dashboard.log", "portal.log", "gateway-*.log", "bridge-*.log"]
        self.assertEqual(stanzas("fusion-moa"), [
            ({f"/opt/fusion-moa/{name}" for name in logs}, daily | {"su fusion fusion"}),
            ({"/opt/fusion-moa/backup-router.log"}, weekly | {"su fusion fusion"}),
        ])
        self.assertEqual(stanzas("fusion-engine"), [
            ({"/opt/fusion-engine/logs/*.log"}, daily | {"su root root"}),
        ])


class AggHistoryBoundsTests(unittest.TestCase):
    start = dt.datetime(2026, 10, 1, tzinfo=dt.timezone.utc)

    def args(self, span, bucket=1):
        return [self.start.isoformat(), (self.start + span).isoformat(), str(bucket)]

    def test_exact_history_limits_are_accepted(self):
        for span, bucket in ((dt.timedelta(days=31), 1440), (dt.timedelta(minutes=2000), 1)):
            with self.subTest(span=span, bucket=bucket):
                with patch.object(agg, "window", return_value={"ok": True}) as window:
                    with contextlib.redirect_stdout(io.StringIO()):
                        agg.main(self.args(span, bucket))
                window.assert_called_once()

    def test_oversized_query_is_rejected_before_aggregation(self):
        for args, limit in (
            (self.args(dt.timedelta(days=31, seconds=1), 1440), "31"),
            (self.args(dt.timedelta(minutes=2000, seconds=1)), "2000"),
        ):
            with self.subTest(args=args):
                with patch.object(agg, "window") as window:
                    with self.assertRaises(SystemExit) as error:
                        agg.main(args)
                window.assert_not_called()
                self.assertIn(limit, str(error.exception))
                self.assertRegex(str(error.exception), r"[\u4e00-\u9fff]")


if __name__ == "__main__":
    unittest.main()
