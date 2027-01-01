"""Private local-file checkpoints, not a process sandbox or a harness resume API.

The caller must stop tools and attest a complete resource inventory. Only trusted
local-file tools are supported: arbitrary Bash, external services, and live
processes are not isolated here. Native harness files are copied, never resumed.
SQLite declarations are canonical POSIX paths relative to the workspace.
"""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
import tempfile
from uuid import NAMESPACE_URL, uuid4, uuid5

from .contracts import ExperimentProtocol, ResourceInventory, SnapshotManifest


ARTIFACTS = {
    "workspace": "workspace", "harness_state": "harness_state",
    "request": "request.json", "gateway_state": "gateway_state.json",
    "configuration": "configuration.json",
}


class SnapshotError(ValueError):
    """The declared environment cannot safely be captured/restored locally."""


def _path(path: Path) -> Path:
    path = Path(path)
    if ".." in path.parts or path.is_symlink():
        raise SnapshotError("path traversal or symlink root is unsupported")
    return path.resolve()


def _disjoint(*paths: Path) -> None:
    for i, left in enumerate(paths):
        for right in paths[i + 1:]:
            if left == right or left in right.parents or right in left.parents:
                raise SnapshotError("source and destination paths must not overlap")


def _inventory(resources: ResourceInventory) -> ResourceInventory:
    resources = ResourceInventory.model_validate(resources.model_dump())
    if not resources.declared_complete or not resources.quiescent:
        raise SnapshotError("complete and quiescent resource inventory required")
    if resources.isolation != "trusted_local_file_tools":
        raise SnapshotError("external harness sandbox is not implemented or verified")
    if (resources.background_pids or resources.external_databases
            or resources.network_services or resources.external_side_effects):
        raise SnapshotError("processes, external databases/services/side effects unsupported")
    paths = resources.sqlite_files
    if len(paths) != len(set(paths)):
        raise SnapshotError("duplicate SQLite declaration")
    for name in paths:
        relative = PurePosixPath(name)
        if (not name or relative.is_absolute() or ".." in relative.parts
                or "\\" in name or str(relative) != name or name == "."):
            raise SnapshotError("SQLite paths must be canonical workspace-relative paths")
    return resources


def _tree(root: Path) -> dict[Path, os.stat_result]:
    """Inspect just the declared trees; reject links and unsupported inode types."""
    entries = {}

    def visit(path):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise SnapshotError("symlinks are unsupported")
        if stat.S_ISREG(info.st_mode):
            if info.st_nlink != 1:
                raise SnapshotError("hardlinks are unsupported")
        elif not stat.S_ISDIR(info.st_mode):
            raise SnapshotError("special files are unsupported")
        if info.st_mode & (stat.S_ISUID | stat.S_ISGID):
            raise SnapshotError("setuid/setgid permissions are unsupported")
        entries[path.relative_to(root)] = info
        if stat.S_ISDIR(info.st_mode):
            for child in sorted(path.iterdir()):
                visit(child)

    visit(root)
    if not stat.S_ISDIR(entries[Path(".")].st_mode):
        raise SnapshotError("workspace/native state must be directories")
    return entries


def _signature(entries):
    return {str(path): (s.st_dev, s.st_ino, s.st_mode, s.st_nlink,
                        s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for path, s in entries.items()}


def _validate_state(workspace, native, work_tree, native_tree, resources):
    if not any(stat.S_ISREG(s.st_mode) and s.st_size for s in native_tree.values()):
        raise SnapshotError("nonempty native harness checkpoint files required")
    declared = {Path(name) for name in resources.sqlite_files}
    for relative in declared:
        if relative not in work_tree or not stat.S_ISREG(work_tree[relative].st_mode):
            raise SnapshotError("declared SQLite database must be an existing regular file")
        if Path(str(relative) + "-journal") in work_tree:
            raise SnapshotError("SQLite rollback journals require external quiescence/recovery")
    for root, entries in ((workspace, work_tree), (native, native_tree)):
        for relative, info in entries.items():
            if not stat.S_ISREG(info.st_mode):
                continue
            with (root / relative).open("rb") as stream:
                is_sqlite = stream.read(16) == b"SQLite format 3\x00"
            if is_sqlite and (root != workspace or relative not in declared):
                raise SnapshotError("undeclared SQLite database; native SQLite needs an adapter")
            if root == workspace and relative in declared and not is_sqlite:
                raise SnapshotError("declared SQLite file is not a SQLite database")


def _private_json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                         indent=2).encode("utf-8") + b"\n"
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write(encoded)


def _copy_file(source, target, mode):
    with source.open("rb") as source_stream, target.open("xb") as target_stream:
        os.chmod(target, 0o600)
        shutil.copyfileobj(source_stream, target_stream)
    os.chmod(target, stat.S_IMODE(mode))


def _backup_sqlite(source, target, mode):
    # Even mode=ro may create/update SHM. Stage DB+WAL first so SQLite never
    # opens original user files. Quiescence/stat checks bound this local copy.
    with tempfile.TemporaryDirectory(prefix=".sqlite-", dir=target.parent) as temp:
        staged = Path(temp) / "source.sqlite"
        _copy_file(source, staged, 0o600)
        wal = Path(str(source) + "-wal")
        if wal.exists():
            _copy_file(wal, Path(str(staged) + "-wal"), 0o600)
        with closing(sqlite3.connect(staged.as_uri() + "?mode=ro", uri=True)) as reader:
            journal_mode = reader.execute("PRAGMA journal_mode").fetchone()[0]
            with closing(sqlite3.connect(target)) as writer:
                os.chmod(target, 0o600)
                reader.backup(writer)
                # Preserve persistent WAL mode, rather than changing the
                # restored database's journaling semantics to DELETE.
                writer.execute("PRAGMA journal_mode=" + ("WAL" if journal_mode == "wal" else "DELETE"))
                if writer.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise SnapshotError("SQLite backup integrity check failed")
        os.chmod(target, stat.S_IMODE(mode))


def _clone(source, destination, entries, sqlite_files=()):
    databases = {Path(name) for name in sqlite_files}
    sidecars = {Path(str(path) + suffix) for path in databases for suffix in ("-wal", "-shm")}
    destination.mkdir(mode=0o700)
    for relative, info in entries.items():
        if relative == Path(".") or relative in sidecars:
            continue
        target = destination / relative
        if stat.S_ISDIR(info.st_mode):
            target.mkdir(mode=0o700)
        elif relative in databases:
            _backup_sqlite(source / relative, target, info.st_mode)
        else:
            _copy_file(source / relative, target, info.st_mode)
        if stat.S_ISREG(info.st_mode):
            os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
    for relative, info in reversed(list(entries.items())):
        if stat.S_ISDIR(info.st_mode):
            os.utime(destination / relative, ns=(info.st_atime_ns, info.st_mtime_ns))
            os.chmod(destination / relative, stat.S_IMODE(info.st_mode))


def _discard_created(destination):
    # Only a directory created exclusively by this operation can reach here.
    for root, directories, _ in os.walk(destination):
        os.chmod(root, 0o700)
        for directory in directories:
            os.chmod(Path(root) / directory, 0o700)
    shutil.rmtree(destination)


def capture_snapshot(destination: Path, source_workspace: Path, harness_state: Path,
                     request: dict, gateway_state: dict, configuration: dict,
                     protocol: ExperimentProtocol, resources: ResourceInventory,
                     environment_id: str, harness_adapter: str) -> SnapshotManifest:
    """Capture a caller-provided native handoff without claiming harness resume."""
    destination, source_workspace, harness_state = map(
        _path, (destination, source_workspace, harness_state))
    _disjoint(destination, source_workspace, harness_state)
    if destination.exists():
        raise FileExistsError(destination)
    resources = _inventory(resources)
    protocol = ExperimentProtocol.model_validate(protocol.model_dump())
    if not protocol.decision.native_harness_checkpoint:
        raise SnapshotError("native harness checkpoint attestation required")
    if not environment_id.strip() or not harness_adapter.strip():
        raise SnapshotError("environment and harness adapter identifiers required")
    work_tree, native_tree = _tree(source_workspace), _tree(harness_state)
    _validate_state(source_workspace, harness_state, work_tree, native_tree, resources)
    # Serialize before creating anything; values must actually be JSON objects.
    values = {"request": request, "gateway_state": gateway_state, "configuration": configuration}
    if any(not isinstance(value, dict) for value in values.values()):
        raise SnapshotError("request, gateway state, and configuration must be objects")
    values = json.loads(json.dumps(values, allow_nan=False, sort_keys=True))
    manifest = SnapshotManifest(
        schema_version="fusion.intervention.snapshot.v1", snapshot_id=uuid4(),
        configuration_id=uuid5(NAMESPACE_URL, json.dumps(values["configuration"], sort_keys=True)),
        protocol=protocol, resources=resources, environment_id=environment_id,
        harness_adapter=harness_adapter, restore_supported=True,
        restore_checks=["complete_quiescent_inventory_attested", "trusted_local_file_tools_only",
                        "regular_files_without_links", "sqlite_consistent_backup",
                        "native_state_copied_not_resumed"], artifacts=dict(ARTIFACTS))
    destination.mkdir(mode=0o700)  # Exclusive: never replace an existing capture.
    try:
        _clone(source_workspace, destination / "workspace", work_tree, resources.sqlite_files)
        _clone(harness_state, destination / "harness_state", native_tree)
        for key, value in values.items():
            _private_json(destination / ARTIFACTS[key], value)
        if (_signature(_tree(source_workspace)) != _signature(work_tree)
                or _signature(_tree(harness_state)) != _signature(native_tree)):
            raise SnapshotError("source changed during capture; quiescence violated")
        _private_json(destination / "manifest.json", manifest.model_dump(mode="json"))
    except BaseException:
        _discard_created(destination)
        raise
    return manifest


def read_snapshot(snapshot_dir: Path) -> dict:
    """Validate a local snapshot; this does not assert native harness resumability."""
    snapshot_dir = _path(snapshot_dir)
    _tree(snapshot_dir)
    manifest = SnapshotManifest.model_validate_json((snapshot_dir / "manifest.json").read_text())
    if manifest.artifacts != ARTIFACTS or not manifest.restore_supported:
        raise SnapshotError("unsupported snapshot artifact paths or restore capability")
    resources = _inventory(manifest.resources)
    if not manifest.protocol.decision.native_harness_checkpoint:
        raise SnapshotError("native harness checkpoint attestation required")
    workspace, native = snapshot_dir / "workspace", snapshot_dir / "harness_state"
    _validate_state(workspace, native, _tree(workspace), _tree(native), resources)
    result = {"workspace": workspace, "harness_state": native,
              "manifest": manifest, "restored": False}
    for key in ("request", "gateway_state", "configuration"):
        value = json.loads((snapshot_dir / ARTIFACTS[key]).read_text())
        if not isinstance(value, dict):
            raise SnapshotError("snapshot JSON state must be an object")
        result[key] = value
    return result


def restore_snapshot(snapshot_dir: Path, branch_dir: Path) -> dict:
    """Restore independent local files. ``restored`` never means harness resumed."""
    snapshot_dir, branch_dir = map(_path, (snapshot_dir, branch_dir))
    _disjoint(snapshot_dir, branch_dir)
    if branch_dir.exists():
        raise FileExistsError(branch_dir)
    result = read_snapshot(snapshot_dir)
    original_tree = _tree(snapshot_dir)
    branch_dir.mkdir(mode=0o700)
    try:
        _clone(result["workspace"], branch_dir / "workspace", _tree(result["workspace"]),
               result["manifest"].resources.sqlite_files)
        _clone(result["harness_state"], branch_dir / "harness_state", _tree(result["harness_state"]))
        for key in ("request", "gateway_state", "configuration"):
            _private_json(branch_dir / ARTIFACTS[key], result[key])
        if _signature(_tree(snapshot_dir)) != _signature(original_tree):
            raise SnapshotError("snapshot changed during restore")
        _private_json(branch_dir / "manifest.json", result["manifest"].model_dump(mode="json"))
    except BaseException:
        _discard_created(branch_dir)
        raise
    return {**result, "workspace": branch_dir / "workspace",
            "harness_state": branch_dir / "harness_state", "restored": True}
