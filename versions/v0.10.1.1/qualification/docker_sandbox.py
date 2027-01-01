"""File-system snapshots for owned, network-isolated B1 qualification containers.

This is not CRIU and does not restore processes, sockets, or container volumes.
An external request gate must establish quiescence and persist the native Harness
session before capture. Its receipt is evidence to check, not proof of resumability.
Docker daemon configuration and containers belonging to other runs are untouched.
"""

from __future__ import annotations

from copy import deepcopy
import json
import re
import subprocess
from uuid import UUID


OWNER_LABEL = "org.fusion-moa.b1.run-id"
CONFIG_FIELDS = ("Env", "Entrypoint", "Cmd", "WorkingDir", "User")
LIMIT_FLAGS = {"Memory": "--memory", "MemorySwap": "--memory-swap",
               "CpuShares": "--cpu-shares", "CpuPeriod": "--cpu-period",
               "CpuQuota": "--cpu-quota", "PidsLimit": "--pids-limit", "ShmSize": "--shm-size"}


class SandboxError(RuntimeError):
    """The narrow file-system recovery contract is not satisfied."""


class OwnedDocker:
    def __init__(self, run_id, *, docker="docker", runner=subprocess.run):
        self.run_id = str(UUID(str(run_id)))
        self.docker = docker
        self.runner = runner

    def _call(self, *args, timeout=60, check=True):
        return self.runner([self.docker, *map(str, args)], capture_output=True,
                           text=True, check=check, timeout=timeout)

    def _object(self, kind, reference):
        result = self._call(kind, "inspect", reference)
        objects = json.loads(result.stdout)
        if not isinstance(objects, list) or len(objects) != 1:
            raise SandboxError("expected exactly one Docker inspect object")
        return objects[0]

    def inspect(self, container):
        value = self._object("container", container)
        if value.get("Config", {}).get("Labels", {}).get(OWNER_LABEL) != self.run_id:
            raise SandboxError("container is not owned by this qualification run")
        return value

    @staticmethod
    def _unmounted(value):
        host = value.get("HostConfig", {})
        if (value.get("Mounts") or value.get("Config", {}).get("Volumes")
                or host.get("Binds") or host.get("Mounts") or host.get("Tmpfs")
                or host.get("VolumesFrom")):
            raise SandboxError("bind, volume, or tmpfs state is not captured by docker commit")

    @classmethod
    def _isolated(cls, value):
        cls._unmounted(value)
        host = value.get("HostConfig", {})
        if host.get("NetworkMode") != "none":
            raise SandboxError("qualification containers must use network=none")
        if (host.get("Privileged") or host.get("Devices") or host.get("DeviceRequests")
                or host.get("PortBindings") or host.get("CapAdd")
                or host.get("PidMode") or host.get("IpcMode") not in (None, "", "private")
                or host.get("RestartPolicy", {}).get("Name") not in (None, "", "no")):
            raise SandboxError("unsupported host privilege, namespace, device, or restart configuration")

    def create(self, image, name_suffix, *, config=None, limits=None):
        """Create and start from an already-cached image; never pull or mount.

        Optional initial config supports Env, WorkingDir, User, Hostname, Cmd,
        and a zero/one-element Entrypoint. Restore uses the committed image's
        complete entrypoint/command without reconstructing it through a shell.
        """
        limits = limits or {}
        if set(limits) - {*LIMIT_FLAGS, "NanoCpus"}:
            raise ValueError("unsupported resource limit; mounts/privileges are not resource limits")
        if any(type(value) is not int for value in limits.values()):
            raise ValueError("Docker resource limits must be integers")
        return self._create(image, name_suffix, config=config or {}, limits=limits)

    def _create(self, image, name_suffix, *, config, limits):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,70}", name_suffix):
            raise ValueError("invalid owned container suffix")
        unknown = set(config) - {*CONFIG_FIELDS, "Hostname"}
        if unknown:
            raise ValueError("unsupported initial container config")
        base = self._object("image", image)  # Pin cached image ID, not a mutable tag.
        self._unmounted(base)
        name = f"fusion-b1-{UUID(self.run_id).hex[:12]}-{name_suffix}"
        args = ["container", "create", "--name", name, "--network", "none",
                "--label", f"{OWNER_LABEL}={self.run_id}"]
        for key, flag in (("WorkingDir", "--workdir"), ("User", "--user"),
                          ("Hostname", "--hostname")):
            if key in config:
                args += [flag, config[key]]
        for value in config.get("Env", []):
            args += ["--env", value]
        if "Entrypoint" in config:
            entrypoint = config["Entrypoint"] or []
            if not isinstance(entrypoint, list) or len(entrypoint) > 1:
                raise ValueError("initial Entrypoint override supports zero or one element")
            args += ["--entrypoint", entrypoint[0] if entrypoint else ""]
        for key, flag in LIMIT_FLAGS.items():
            if limits.get(key):
                args += [flag, str(limits[key])]
        if limits.get("NanoCpus"):
            args += ["--cpus", str(limits["NanoCpus"] / 1_000_000_000)]
        args += [base["Id"]]
        if "Cmd" in config:
            command = config["Cmd"]
            if not isinstance(command, list) or not command:
                raise ValueError("initial Cmd override must be a nonempty argv list")
            args += command
        identifier = self._call(*args).stdout.strip()
        try:
            self._isolated(self.inspect(identifier))
            self._call("container", "start", identifier)
            return identifier
        except BaseException:
            self.cleanup(identifier)
            raise

    def processes(self, container):
        """Host-PID inventory; no tool exec is started inside the source container."""
        self.inspect(container)
        result = self._call("container", "top", container, "-eo", "pid,ppid,args")
        rows = []
        for line in result.stdout.splitlines()[1:]:
            values = line.strip().split(None, 2)
            if len(values) != 3:
                raise SandboxError("unrecognized Docker process inventory")
            rows.append({"pid": int(values[0]), "ppid": int(values[1]), "args": values[2]})
        return rows

    @staticmethod
    def _check_quiescence(receipt, processes):
        if (receipt.get("pending_tool_operations") != 0
                or receipt.get("request_boundary_pending") is not True
                or receipt.get("active_servers") != []
                or receipt.get("external_side_effects") != []):
            raise SandboxError("verified quiescent request-boundary receipt required")
        allowed = receipt.get("allowed_processes")
        if not isinstance(allowed, list) or not allowed:
            raise SandboxError("explicit observed process inventory required")
        expected = []
        for process in allowed:
            role = process.get("role")
            if role not in ("idle_init", "native_harness_waiting", "qualification_transport"):
                raise SandboxError("active tooling/server process cannot be snapshotted")
            if role == "native_harness_waiting" and receipt.get("native_session_persisted") is not True:
                raise SandboxError("waiting Harness requires persisted native session, not process memory")
            if role == "qualification_transport" and receipt.get("transport_scope") != "stdio_loopback_only":
                raise SandboxError("qualification transport must be explicitly scoped to stdio/loopback")
            expected.append({key: process[key] for key in ("pid", "ppid", "args")})
        if sorted(expected, key=lambda p: p["pid"]) != sorted(processes, key=lambda p: p["pid"]):
            raise SandboxError("live process inventory differs from quiescence receipt")

    def capture(self, container, image_tag, quiescence_receipt):
        """Commit only filesystem/config at a verified boundary; always unpause.

        All mounts are rejected. Native session qualification is a separate gate;
        a receipt supplied here cannot establish that stock Claude can resume it.
        """
        source = self.inspect(container)
        self._isolated(source)
        if not source.get("State", {}).get("Running") or source["State"].get("Paused"):
            raise SandboxError("capture needs an owned running, unpaused container")
        if not isinstance(image_tag, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.:/-]*", image_tag):
            raise ValueError("invalid snapshot image tag")
        exists = self._call("image", "inspect", image_tag, check=False)
        if exists.returncode == 0:
            raise SandboxError("snapshot image already exists; preserve prior snapshots")
        if "No such image" not in exists.stderr:
            raise SandboxError("cannot establish that snapshot image tag is unused")
        self._check_quiescence(quiescence_receipt, self.processes(container))
        self._call("container", "pause", container)
        try:
            paused = self.inspect(container)
            self._isolated(paused)
            self._check_quiescence(quiescence_receipt, self.processes(container))
            image = self._call("container", "commit", "--pause=false", container,
                               image_tag, timeout=180).stdout.strip()
            committed = self._object("image", image)
            for key in CONFIG_FIELDS:
                if committed.get("Config", {}).get(key) != source.get("Config", {}).get(key):
                    raise SandboxError(f"committed image changed {key}")
            return {"schema_version": "fusion.b1.docker_filesystem.v1", "run_id": self.run_id,
                    "image_id": committed["Id"], "image_tag": image_tag,
                    "source_container_id": source["Id"], "config": deepcopy(source["Config"]),
                    "host_config": deepcopy(source["HostConfig"]),
                    "quiescence_receipt": deepcopy(quiescence_receipt),
                    "process_memory_restored": False, "transport_process_restored": False,
                    "mounts_captured": False}
        finally:
            self._call("container", "unpause", container)

    def restore(self, snapshot, name_suffix):
        if (snapshot.get("schema_version") != "fusion.b1.docker_filesystem.v1"
                or snapshot.get("run_id") != self.run_id):
            raise SandboxError("snapshot is not owned by this qualification run")
        image = self._object("image", snapshot["image_id"])
        if image.get("Config", {}).get("Labels", {}).get(OWNER_LABEL) != self.run_id:
            raise SandboxError("committed image owner differs")
        self._isolated({"Config": snapshot["config"], "HostConfig": snapshot["host_config"]})
        for key in CONFIG_FIELDS:
            if image.get("Config", {}).get(key) != snapshot["config"].get(key):
                raise SandboxError(f"snapshot image config mismatch: {key}")
        config = {"Hostname": snapshot["config"]["Hostname"]}
        container = self._create(snapshot["image_id"], name_suffix, config=config,
                                 limits=snapshot["host_config"])
        try:
            restored = self.inspect(container)
            for key in (*CONFIG_FIELDS, "Hostname"):
                if restored["Config"].get(key) != snapshot["config"].get(key):
                    raise SandboxError(f"restored container changed {key}")
            return container
        except BaseException:
            self.cleanup(container)
            raise

    def exec(self, container, argv, *, timeout=60):
        self._isolated(self.inspect(container))
        if not isinstance(argv, (list, tuple)) or not argv or not all(isinstance(a, str) for a in argv):
            raise ValueError("exec requires a nonempty argv, not a shell string")
        return self._call("container", "exec", container, *argv, timeout=timeout, check=False)

    def cleanup(self, container=None):
        """Remove only this run's labelled containers; retain committed images."""
        identifiers = ([container] if container is not None else
                       self._call("container", "ls", "-aq", "--filter",
                                  f"label={OWNER_LABEL}={self.run_id}").stdout.split())
        for identifier in identifiers:
            owned = self.inspect(identifier)
            self._call("container", "rm", "-f", owned["Id"])
