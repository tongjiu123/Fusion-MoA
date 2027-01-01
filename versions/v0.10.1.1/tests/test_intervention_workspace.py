"""Actual file/SQLite snapshot regression tests; no models or servers."""

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from controlled_intervention.contracts import ExperimentProtocol, ResourceInventory
from controlled_intervention.workspace import (
    SnapshotError, capture_snapshot, read_snapshot, restore_snapshot,
)


def protocol():
    return ExperimentProtocol(
        schema_version="fusion.intervention.protocol.v1", protocol_id=uuid4(),
        run_id=uuid4(), group_id=uuid4(), decision={"registration_id": uuid4(),
        "external_request_index": 2, "selected_before_outcome": True,
        "pending_tool_operations": 0, "native_harness_checkpoint": True},
        randomization="complete_block_random_permutation", seed=17,
        remaining_agent_seconds=20, verifier_seconds=5,
        memo_condition="shared_precomputed", followup_policy="inherited_auto",
        domain="synthetic", authorized_isolated_research=True,
    )


def fingerprint(root):
    return {str(p.relative_to(root)): (p.read_bytes(), stat.S_IMODE(p.stat().st_mode),
                                     p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


class InterventionWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.native = self.root / "source", self.root / "native"
        self.source.mkdir()
        self.native.mkdir()
        (self.source / "artifact.txt").write_bytes(b"original\x00bytes\n")
        executable = self.source / "run.sh"
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o751)
        (self.native / "checkpoint.json").write_text('{"step":2,"native":true}')
        self.resources = ResourceInventory(declared_complete=True, quiescent=True,
                                           isolation="trusted_local_file_tools")
        self.destination = self.root / "snapshot"

    def capture(self, **changes):
        args = dict(destination=self.destination, source_workspace=self.source,
                    harness_state=self.native, request={"messages": [{"role": "user", "content": "task"}]},
                    gateway_state={"compact": {"active": True}, "episode": ["one"]},
                    configuration={"timeout": 20}, protocol=protocol(), resources=self.resources,
                    environment_id="local-fixture", harness_adapter="synthetic-native-files")
        args.update(changes)
        return capture_snapshot(**args)

    def test_roundtrip_two_independent_branches_preserves_bytes_and_permissions(self):
        before = fingerprint(self.source), fingerprint(self.native)
        manifest = self.capture()
        a = restore_snapshot(self.destination, self.root / "branch-a")
        b = restore_snapshot(self.destination, self.root / "branch-b")
        self.assertTrue(a["restored"])
        self.assertEqual(a["manifest"], manifest)
        self.assertEqual(fingerprint(self.source), before[0])
        self.assertEqual(fingerprint(self.native), before[1])
        self.assertEqual((a["workspace"] / "artifact.txt").read_bytes(), b"original\x00bytes\n")
        self.assertEqual(fingerprint(a["workspace"]), before[0])
        self.assertEqual(fingerprint(a["harness_state"]), before[1])
        self.assertEqual(stat.S_IMODE((a["workspace"] / "run.sh").stat().st_mode), 0o751)
        self.assertEqual(stat.S_IMODE(self.destination.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.destination / "manifest.json").stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE((self.root / "branch-a").stat().st_mode), 0o700)
        (a["workspace"] / "artifact.txt").write_text("changed")
        (a["harness_state"] / "checkpoint.json").write_text("changed native")
        a["gateway_state"]["episode"].append("two")
        self.assertEqual((b["workspace"] / "artifact.txt").read_bytes(), b"original\x00bytes\n")
        self.assertEqual(b["gateway_state"]["episode"], ["one"])
        self.assertNotEqual((b["harness_state"] / "checkpoint.json").read_text(), "changed native")
        self.assertEqual(fingerprint(self.source), before[0])
        self.assertEqual(fingerprint(self.native), before[1])
        self.assertFalse(read_snapshot(self.destination)["restored"])
        self.assertIn("native_state_copied_not_resumed", manifest.restore_checks)

    def test_wal_backup_retains_only_committed_transactions_without_source_mutation(self):
        database = self.source / "state.sqlite"
        connection = sqlite3.connect(database)
        self.addCleanup(connection.close)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA wal_autocheckpoint=0")
        connection.execute("CREATE TABLE items (name TEXT PRIMARY KEY, value INTEGER)")
        connection.executemany("INSERT INTO items VALUES (?, ?)", [("left", 10), ("right", 20)])
        connection.commit()
        connection.execute("BEGIN")
        connection.execute("UPDATE items SET value = 999 WHERE name = 'left'")
        self.resources.sqlite_files = ["state.sqlite"]
        before = fingerprint(self.source)
        self.capture()
        self.assertEqual(fingerprint(self.source), before)
        for suffix in ("-wal", "-shm"):
            self.assertFalse((self.destination / "workspace" / ("state.sqlite" + suffix)).exists())
        a = restore_snapshot(self.destination, self.root / "branch-a")
        b = restore_snapshot(self.destination, self.root / "branch-b")
        for branch in (a, b):
            with closing(sqlite3.connect(branch["workspace"] / "state.sqlite")) as restored:
                self.assertEqual(restored.execute("PRAGMA journal_mode").fetchone(), ("wal",))
                self.assertEqual(restored.execute("SELECT * FROM items ORDER BY name").fetchall(),
                                 [("left", 10), ("right", 20)])
                self.assertEqual(restored.execute("PRAGMA quick_check").fetchone(), ("ok",))
        with closing(sqlite3.connect(a["workspace"] / "state.sqlite")) as changed:
            changed.execute("UPDATE items SET value = -1")
            changed.commit()
        with closing(sqlite3.connect(b["workspace"] / "state.sqlite")) as unchanged:
            self.assertEqual(unchanged.execute("SELECT SUM(value) FROM items").fetchone(), (30,))
        self.assertEqual(fingerprint(self.source), before)

    def test_unsupported_or_incomplete_inventory_leaves_no_snapshot(self):
        cases = [dict(declared_complete=False), dict(quiescent=False),
                 dict(background_pids=[os.getpid()]), dict(external_databases=["remote-db"]),
                 dict(network_services=["http://localhost"]), dict(external_side_effects=["email"]),
                 dict(isolation="external_harness_sandbox")]
        for changes in cases:
            with self.subTest(changes=changes):
                resource = self.resources.model_copy(update=changes)
                with self.assertRaises(SnapshotError):
                    self.capture(resources=resource)
                self.assertFalse(self.destination.exists())

    def test_nonempty_native_files_and_native_checkpoint_attestation_required(self):
        native_file = self.native / "checkpoint.json"
        native_file.write_bytes(b"")
        with self.assertRaisesRegex(SnapshotError, "nonempty native"):
            self.capture()
        self.assertFalse(self.destination.exists())
        native_file.write_text("native")
        registration = protocol()
        registration.decision.native_harness_checkpoint = False
        with self.assertRaisesRegex(SnapshotError, "attestation"):
            self.capture(protocol=registration)
        self.assertFalse(self.destination.exists())

    def test_mutated_protocol_does_not_bypass_pending_tool_or_preregistration_gate(self):
        for key, value in (("pending_tool_operations", 1), ("selected_before_outcome", False)):
            with self.subTest(key=key):
                registration = protocol()
                setattr(registration.decision, key, value)
                with self.assertRaises(ValueError):
                    self.capture(protocol=registration)
                self.assertFalse(self.destination.exists())

    def test_symlink_hardlink_and_special_file_refused(self):
        bad = self.source / "unsafe"
        constructors = [lambda: bad.symlink_to(self.native / "checkpoint.json"),
                        lambda: os.link(self.native / "checkpoint.json", bad),
                        lambda: os.mkfifo(bad)]
        for construct in constructors:
            construct()
            try:
                with self.assertRaises(SnapshotError):
                    self.capture()
                self.assertFalse(self.destination.exists())
            finally:
                bad.unlink()

    def test_unsafe_sqlite_declarations_refused(self):
        for name in ("../outside.sqlite", "/absolute.sqlite", "a/../db.sqlite", "./db.sqlite", "a\\db.sqlite", "missing.sqlite"):
            with self.subTest(name=name):
                with self.assertRaises(SnapshotError):
                    self.capture(resources=self.resources.model_copy(update={"sqlite_files": [name]}))
                self.assertFalse(self.destination.exists())

    def test_undeclared_database_and_native_database_refused(self):
        for root in (self.source, self.native):
            database = root / "unregistered.db"
            with closing(sqlite3.connect(database)) as connection:
                connection.execute("CREATE TABLE state (value INTEGER)")
            try:
                with self.assertRaisesRegex(SnapshotError, "undeclared SQLite"):
                    self.capture()
                self.assertFalse(self.destination.exists())
            finally:
                database.unlink()

    def test_path_overlap_traversal_and_overwrite_refused(self):
        for destination in (self.source / "capture", self.root, self.native / "capture",
                            self.root / "new" / ".." / "snapshot"):
            with self.subTest(destination=destination), self.assertRaises(SnapshotError):
                self.capture(destination=destination)
        self.capture()
        original = fingerprint(self.destination)
        with self.assertRaises(FileExistsError):
            self.capture()
        with self.assertRaises(SnapshotError):
            restore_snapshot(self.destination, self.destination / "branch")
        branch = self.root / "branch"
        branch.mkdir()
        (branch / "keep").write_text("user data")
        with self.assertRaises(FileExistsError):
            restore_snapshot(self.destination, branch)
        self.assertEqual((branch / "keep").read_text(), "user data")
        self.assertEqual(fingerprint(self.destination), original)

    def test_tampered_manifest_paths_refused(self):
        self.capture()
        manifest_path = self.destination / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["artifacts"]["workspace"] = "../source"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(SnapshotError):
            restore_snapshot(self.destination, self.root / "branch")
        self.assertFalse((self.root / "branch").exists())

    def test_checkpoint_symlink_refused_during_restore(self):
        self.capture()
        native = self.destination / "harness_state" / "checkpoint.json"
        native.unlink()
        native.symlink_to(self.native / "checkpoint.json")
        with self.assertRaisesRegex(SnapshotError, "symlink"):
            restore_snapshot(self.destination, self.root / "branch")
        self.assertFalse((self.root / "branch").exists())

    def test_failed_capture_removes_new_output_and_preserves_sources(self):
        before = fingerprint(self.source), fingerprint(self.native)
        with patch("controlled_intervention.workspace._private_json", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.capture()
        self.assertFalse(self.destination.exists())
        self.assertEqual(fingerprint(self.source), before[0])
        self.assertEqual(fingerprint(self.native), before[1])

    def test_failed_restore_removes_only_new_branch(self):
        self.capture()
        before = fingerprint(self.destination)
        branch = self.root / "failed-branch"
        with patch("controlled_intervention.workspace._private_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                restore_snapshot(self.destination, branch)
        self.assertFalse(branch.exists())
        self.assertEqual(fingerprint(self.destination), before)


if __name__ == "__main__":
    unittest.main()
