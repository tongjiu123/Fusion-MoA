"""Mocked Docker CLI contract checks; these are not real recovery qualification."""

from copy import deepcopy
import json
import subprocess
from types import SimpleNamespace
import unittest
from uuid import uuid4

from qualification.docker_sandbox import OwnedDocker, OWNER_LABEL, SandboxError


class DockerFixture:
    def __init__(self):
        self.calls, self.containers = [], {}
        self.config = {"Env": ["PATH=/bin", "SAMPLE=two words"], "Entrypoint": None,
                       "Cmd": ["sleep", "infinity"], "WorkingDir": "/app/dclm",
                       "User": "1000:1000", "Labels": {}, "Volumes": None}
        self.images = {"cached": {"Id": "sha256:base", "Config": deepcopy(self.config)}}
        self.images["sha256:base"] = self.images["cached"]
        self.processes = [{"pid": 100, "ppid": 1, "args": "sleep infinity"},
                          {"pid": 101, "ppid": 100, "args": "/opt/claude-code/claude -p"}]
        self.fail_commit = False

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        args = argv[1:]
        stdout, stderr, code = "", "", 0
        if args[:2] == ["image", "inspect"]:
            obj = self.images.get(args[2])
            if obj:
                stdout = json.dumps([obj])
            else:
                code, stderr = 1, "Error: No such image: " + args[2]
        elif args[:2] == ["container", "inspect"]:
            stdout = json.dumps([self.containers[args[2]]])
        elif args[:2] == ["container", "create"]:
            # The helper pins image IDs; flags before it are simple pairs.
            image_index = next(i for i, arg in enumerate(args) if arg.startswith("sha256:"))
            config = deepcopy(self.images[args[image_index]]["Config"])
            flags = list(zip(args[2:image_index:2], args[3:image_index:2]))
            name = dict(flags)["--name"]
            for flag, value in flags:
                if flag == "--label":
                    key, val = value.split("=", 1)
                    config.setdefault("Labels", {})[key] = val
                elif flag == "--hostname":
                    config["Hostname"] = value
                elif flag == "--workdir":
                    config["WorkingDir"] = value
                elif flag == "--user":
                    config["User"] = value
                elif flag == "--env":
                    config.setdefault("Env", []).append(value)
                elif flag == "--entrypoint":
                    config["Entrypoint"] = [value] if value else []
            config.setdefault("Hostname", "source-host")
            if args[image_index + 1:]:
                config["Cmd"] = args[image_index + 1:]
            identifier = "container-" + str(len(self.containers) + 1)
            self.containers[identifier] = {"Id": identifier, "Name": name,
                "Config": config, "HostConfig": {"NetworkMode": "none", "IpcMode": "private",
                "RestartPolicy": {"Name": "no"}}, "Mounts": [],
                "State": {"Running": False, "Paused": False}}
            stdout = identifier + "\n"
        elif args[:2] == ["container", "start"]:
            self.containers[args[2]]["State"]["Running"] = True
        elif args[:2] == ["container", "top"]:
            stdout = "PID PPID COMMAND\n" + "\n".join(
                f'{p["pid"]} {p["ppid"]} {p["args"]}' for p in self.processes)
        elif args[:2] in (["container", "pause"], ["container", "unpause"]):
            self.containers[args[2]]["State"]["Paused"] = args[1] == "pause"
        elif args[:2] == ["container", "commit"]:
            if self.fail_commit:
                raise subprocess.CalledProcessError(1, argv, stderr="commit failed")
            identifier, tag = args[3:]
            image = {"Id": "sha256:snapshot", "Config": deepcopy(self.containers[identifier]["Config"])}
            self.images[tag] = self.images[image["Id"]] = image
            stdout = image["Id"] + "\n"
        elif args[:2] == ["container", "exec"]:
            stdout = "actual tool output"
        elif args[:2] == ["container", "ls"]:
            owner = args[-1].removeprefix("label=")
            key, value = owner.split("=", 1)
            stdout = "\n".join(c["Id"] for c in self.containers.values()
                               if c["Config"]["Labels"].get(key) == value)
        elif args[:3] == ["container", "rm", "-f"]:
            del self.containers[args[3]]
        else:
            raise AssertionError(argv)
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=code)


class B1DockerSandboxTests(unittest.TestCase):
    def setUp(self):
        self.fixture = DockerFixture()
        self.owner = OwnedDocker(uuid4(), runner=self.fixture)
        self.source = self.owner.create("cached", "source")

    def receipt(self):
        return {"pending_tool_operations": 0, "request_boundary_pending": True,
                "active_servers": [], "external_side_effects": [], "native_session_persisted": True,
                "allowed_processes": [{**p, "role": "idle_init" if p["pid"] == 100
                                        else "native_harness_waiting"} for p in self.fixture.processes]}

    def capture(self):
        return self.owner.capture(self.source, "fusion-b1:test", self.receipt())

    def test_create_is_cached_owned_network_none_without_mounts_or_shell(self):
        create = next(args for args, _ in self.fixture.calls if args[1:3] == ["container", "create"])
        self.assertIn("sha256:base", create)
        self.assertIn("none", create)
        self.assertIn(f"{OWNER_LABEL}={self.owner.run_id}", create)
        self.assertNotIn("cached", create)
        self.assertFalse(any("pull" in args or "--mount" in args or "--volume" in args
                             for args, _ in self.fixture.calls))

    def test_roundtrip_four_distinct_containers_preserves_config_and_source(self):
        before = deepcopy(self.fixture.containers[self.source])
        snapshot = self.capture()
        branches = [self.owner.restore(snapshot, f"arm-{i}") for i in range(4)]
        self.assertEqual(len(set(branches)), 4)
        for branch in branches:
            self.assertEqual(self.fixture.containers[branch]["Config"], before["Config"])
        self.assertEqual(self.fixture.containers[self.source], before)
        self.assertFalse(snapshot["process_memory_restored"])
        self.assertFalse(snapshot["mounts_captured"])
        commands = [args[2] for args, _ in self.fixture.calls if args[1] == "container"]
        self.assertLess(commands.index("pause"), commands.index("commit"))
        self.assertLess(commands.index("commit"), commands.index("unpause"))

    def test_all_unsupported_mount_types_refused_before_pause(self):
        for location, key, value in (("root", "Mounts", [{"Type": "bind"}]),
                                    ("Config", "Volumes", {"/data": {}}),
                                    ("HostConfig", "Binds", ["/host:/data"]),
                                    ("HostConfig", "Mounts", [{"Type": "volume"}]),
                                    ("HostConfig", "Tmpfs", {"/tmp": ""}),
                                    ("HostConfig", "VolumesFrom", ["other"])):
            with self.subTest(key=key):
                obj = self.fixture.containers[self.source]
                target = obj if location == "root" else obj[location]
                previous = target.get(key)
                target[key] = value
                with self.assertRaisesRegex(SandboxError, "not captured"):
                    self.capture()
                target[key] = previous
        self.assertFalse(any(args[1:3] == ["container", "pause"] for args, _ in self.fixture.calls))

    def test_cached_image_declared_volume_refused_without_create(self):
        self.fixture.images["cached"]["Config"]["Volumes"] = {"/data": {}}
        count = len(self.fixture.containers)
        with self.assertRaises(SandboxError):
            self.owner.create("cached", "bad")
        self.assertEqual(len(self.fixture.containers), count)

    def test_process_receipt_requires_exact_observation_and_persisted_native_state(self):
        for change in ({"pending_tool_operations": 1}, {"request_boundary_pending": False},
                       {"active_servers": ["httpd"]}, {"external_side_effects": ["email"]},
                       {"native_session_persisted": False}, {"allowed_processes": []}):
            with self.subTest(change=change), self.assertRaises(SandboxError):
                self.owner.capture(self.source, "fusion-b1:test", {**self.receipt(), **change})
        receipt = self.receipt()
        receipt["allowed_processes"][1]["role"] = "active_tool"
        with self.assertRaisesRegex(SandboxError, "active tooling"):
            self.owner.capture(self.source, "fusion-b1:test", receipt)
        receipt = self.receipt()
        self.fixture.processes.append({"pid": 200, "ppid": 101, "args": "bash side-effect.sh"})
        with self.assertRaisesRegex(SandboxError, "differs"):
            self.owner.capture(self.source, "fusion-b1:test", receipt)

    def test_commit_failure_always_unpauses_source(self):
        self.fixture.fail_commit = True
        with self.assertRaises(subprocess.CalledProcessError):
            self.capture()
        self.assertFalse(self.fixture.containers[self.source]["State"]["Paused"])
        self.assertEqual(self.fixture.calls[-1][0][1:3], ["container", "unpause"])

    def test_existing_image_never_overwritten(self):
        self.capture()
        commits = sum(args[1:3] == ["container", "commit"] for args, _ in self.fixture.calls)
        with self.assertRaisesRegex(SandboxError, "already exists"):
            self.capture()
        self.assertEqual(commits, sum(args[1:3] == ["container", "commit"] for args, _ in self.fixture.calls))

    def test_host_network_privilege_devices_or_restart_not_restored(self):
        host = self.fixture.containers[self.source]["HostConfig"]
        for key, value in (("NetworkMode", "host"), ("Privileged", True),
                           ("DeviceRequests", [{"Count": -1}]), ("PidMode", "host"),
                           ("RestartPolicy", {"Name": "always"})):
            with self.subTest(key=key):
                before = deepcopy(host)
                host[key] = value
                with self.assertRaises(SandboxError):
                    self.capture()
                host.clear()
                host.update(before)

    def test_restore_refuses_other_run_or_changed_image_config(self):
        snapshot = self.capture()
        with self.assertRaisesRegex(SandboxError, "owned"):
            self.owner.restore({**snapshot, "run_id": str(uuid4())}, "foreign")
        self.fixture.images[snapshot["image_id"]]["Config"]["Cmd"] = ["other"]
        with self.assertRaisesRegex(SandboxError, "config mismatch"):
            self.owner.restore(snapshot, "changed")

    def test_exec_uses_owned_id_and_argv_and_records_nonzero_exit(self):
        output = self.owner.exec(self.source, ["printf", "literal ; not a host shell"], timeout=5)
        self.assertEqual(output.stdout, "actual tool output")
        argv, kwargs = self.fixture.calls[-1]
        self.assertEqual(argv[-2:], ["printf", "literal ; not a host shell"])
        self.assertEqual(kwargs["timeout"], 5)
        self.assertFalse(kwargs["check"])
        with self.assertRaises(ValueError):
            self.owner.exec(self.source, "echo not argv")

    def test_cleanup_ignores_other_owned_runs_and_preserves_snapshot_images(self):
        snapshot = self.capture()
        other = OwnedDocker(uuid4(), runner=self.fixture)
        foreign = other.create("cached", "foreign")
        with self.assertRaisesRegex(SandboxError, "not owned"):
            self.owner.cleanup(foreign)
        self.owner.cleanup()
        self.assertEqual(set(self.fixture.containers), {foreign})
        self.assertIn(snapshot["image_id"], self.fixture.images)

    def test_initial_overrides_are_argument_lists_not_shell_templates(self):
        container = self.owner.create("cached", "custom", config={"Cmd": ["sleep", "100"],
                                      "Entrypoint": [], "WorkingDir": "/other", "User": "42:43"})
        config = self.fixture.containers[container]["Config"]
        self.assertEqual(config["Cmd"], ["sleep", "100"])
        self.assertEqual(config["Entrypoint"], [])
        self.assertEqual(config["WorkingDir"], "/other")
        self.assertEqual(config["User"], "42:43")
        with self.assertRaises(ValueError):
            self.owner.create("cached", "bad", config={"Mounts": []})

    def test_explicit_resource_limits_remain_container_local(self):
        self.owner.create("cached", "limited", limits={"NanoCpus": 1_000_000_000,
                                                       "Memory": 2_147_483_648})
        command = next(args for args, _ in reversed(self.fixture.calls)
                       if args[1:3] == ["container", "create"])
        self.assertEqual(command[command.index("--cpus") + 1], "1.0")
        self.assertEqual(command[command.index("--memory") + 1], "2147483648")
        with self.assertRaises(ValueError):
            self.owner.create("cached", "bad-limit", limits={"Privileged": True})

    def test_stdio_transport_is_transient_and_not_a_restored_task_service(self):
        self.fixture.processes.append({"pid": 104, "ppid": 1, "args": "python3 /tmp/relay.py --child"})
        receipt = self.receipt()
        receipt["allowed_processes"][-1]["role"] = "qualification_transport"
        with self.assertRaisesRegex(SandboxError, "stdio/loopback"):
            self.owner.capture(self.source, "fusion-b1:test", receipt)
        receipt["transport_scope"] = "stdio_loopback_only"
        snapshot = self.owner.capture(self.source, "fusion-b1:test", receipt)
        self.assertFalse(snapshot["transport_process_restored"])
        self.assertFalse(snapshot["process_memory_restored"])


if __name__ == "__main__":
    unittest.main()
