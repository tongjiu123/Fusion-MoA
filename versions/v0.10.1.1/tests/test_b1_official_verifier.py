"""Mocked verifier orchestration, never model calls or official task claims."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from uuid import uuid4

from qualification.docker_sandbox import OwnedDocker, OWNER_LABEL, SandboxError
from qualification.official_verifier import (PATH_MODE_ENV, UV_DEFAULT_INDEX_ENV, classify_official_artifacts,
                                             run_official_verifier, verifier_path_mode,
                                             verifier_uv_default_index)

# The exact legacy harness environment (harness_python_first must reproduce it).
HARNESS_LD_LIBRARY_PATH = "LD_LIBRARY_PATH=/opt/fusion-harness-python/lib"
HARNESS_PATH = ("PATH=/opt/fusion-harness-python/bin:/root/.local/bin:/opt/fusion-node/bin:/usr/local/bin:"
                "/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin")


def ctrf(statuses):
    tests = [{"name": f"test_{index}", "status": status} for index, status in enumerate(statuses)]
    return {"results": {"tests": tests, "summary": {"tests": len(tests),
            **{key: statuses.count(key) for key in ("passed", "failed", "skipped", "pending", "other")}}}}


class VerifierDockerFixture:
    def __init__(self, owner):
        self.calls = []
        self.container = {"Id": "branch-1", "Config": {"Labels": {OWNER_LABEL: owner},
                           "WorkingDir": "/app/dclm", "Volumes": None},
                          "HostConfig": {"NetworkMode": "none"}, "Mounts": [],
                          "State": {"Running": True, "Paused": False},
                          "NetworkSettings": {"Networks": {"none": {}}}}
        self.reward, self.report = "1\n", ctrf(["passed", "passed", "passed"])
        self.exit_code = 0
        self.stale = False
        self.host_timeout = False
        self.fail_connect = False
        self.fail_artifacts = False
        self.copied_tests = None

    def __call__(self, argv, **kwargs):
        self.calls.append((argv, kwargs))
        args = argv[1:]
        stdout, stderr, code = "", "", 0
        networks = self.container["NetworkSettings"]["Networks"]
        if args[:2] == ["container", "inspect"]:
            stdout = json.dumps([self.container])
        elif args[:2] == ["network", "inspect"]:
            stdout = json.dumps([{"Name": "bridge", "Driver": "bridge"}])
        elif args[:2] == ["network", "disconnect"]:
            del networks[args[2]]
        elif args[:2] == ["network", "connect"]:
            if args[2] == "bridge" and self.fail_connect:
                raise subprocess.CalledProcessError(1, argv, stderr="network unavailable")
            networks[args[2]] = {}
        elif args[:2] == ["container", "exec"]:
            if "/tests/test.sh" in args:
                if self.host_timeout:
                    raise subprocess.TimeoutExpired(argv, kwargs["timeout"], output=b"started\n", stderr=b"slow\n")
                code, stdout = self.exit_code, "original task verifier stdout\n"
            else:
                code = 1 if self.stale else 0
        elif args[:2] == ["container", "cp"]:
            if args[2].endswith(":/logs/verifier/."):
                if self.fail_artifacts:
                    raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
                raw = Path(args[3])
                if self.reward is not None:
                    (raw / "reward.txt").write_text(self.reward)
                if self.report is not None:
                    (raw / "ctrf.json").write_text(json.dumps(self.report))
            else:
                self.copied_tests = {str(path.relative_to(args[2])): path.read_bytes()
                                     for path in Path(args[2]).rglob("*") if path.is_file()}
        elif args[:2] == ["container", "stop"]:
            self.container["State"]["Running"] = False
        else:
            raise AssertionError(argv)
        return SimpleNamespace(returncode=code, stdout=stdout, stderr=stderr)


class B1OfficialVerifierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = self.root / "task"
        tests = self.task / "tests"
        tests.mkdir(parents=True)
        (tests / "test.sh").write_bytes(b"#!/bin/bash\n# original verifier, unchanged\n")
        (tests / "test_outputs.py").write_bytes(b"def test_fixture(): pass\n")
        (tests / "fixture.json").write_bytes(b'{"original":"asset"}')
        self.run_id = str(uuid4())
        self.fixture = VerifierDockerFixture(self.run_id)
        self.docker = OwnedDocker(self.run_id, runner=self.fixture)
        self.output = self.root / "result"
        # Ambient shell settings must not leak into these mocked runs.
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(UV_DEFAULT_INDEX_ENV, None)
        os.environ.pop(PATH_MODE_ENV, None)

    def verifier_command(self):
        return next(args for args, _ in self.fixture.calls if "/tests/test.sh" in args)

    def run_verifier(self, **kwargs):
        return run_official_verifier(self.docker, "branch-1", self.task, self.output, **kwargs)

    def test_original_tests_unchanged_root_cwd_and_independent_raw_score(self):
        before = {str(path.relative_to(self.task / "tests")): path.read_bytes()
                  for path in (self.task / "tests").rglob("*") if path.is_file()}
        result = self.run_verifier()
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["reward"], 1)
        self.assertEqual(result["test_count"], 3)
        self.assertEqual(self.fixture.copied_tests, before)
        command = self.verifier_command()
        self.assertEqual(command[-2:], ["bash", "/tests/test.sh"])
        self.assertEqual(command[command.index("--user") + 1], "0")
        self.assertEqual(command[command.index("--workdir") + 1], "/app/dclm")
        self.assertEqual(result["generation_tokens"], None)
        self.assertGreaterEqual(result["verifier_wall_seconds"], 0)
        self.assertEqual((self.output / "raw" / "reward.txt").read_text(), "1\n")
        self.assertEqual(json.loads((self.output / "result.json").read_text()), result)

    def test_uv_default_index_is_not_passed_when_unconfigured(self):
        result = self.run_verifier()
        self.assertEqual(result["status"], "pass")
        command = self.verifier_command()
        self.assertFalse(any(str(arg).startswith("UV_DEFAULT_INDEX=") for arg in command))
        self.assertIn("UV_DOWNLOAD_URL=file:///opt/fusion-verifier/uv-0.9.5", command)
        self.assertIsNone(result["dependency_sources"]["uv_default_index"])
        self.assertEqual(result["dependency_sources"]["uv_default_index_env"], UV_DEFAULT_INDEX_ENV)
        self.assertNotIn("tuna", json.dumps(result))
        self.assertIsNone(json.loads((self.output / "result.json").read_text())
                          ["dependency_sources"]["uv_default_index"])

    def test_empty_uv_default_index_means_uv_default(self):
        os.environ[UV_DEFAULT_INDEX_ENV] = "  "
        result = self.run_verifier()
        self.assertFalse(any(str(arg).startswith("UV_DEFAULT_INDEX=") for arg in self.verifier_command()))
        self.assertIsNone(result["dependency_sources"]["uv_default_index"])

    def test_configured_uv_default_index_is_passed_and_recorded(self):
        index = "https://pypi.org/simple"
        os.environ[UV_DEFAULT_INDEX_ENV] = index
        result = self.run_verifier()
        command = self.verifier_command()
        position = command.index("UV_DEFAULT_INDEX=" + index)
        self.assertEqual(command[position - 1], "-e")
        self.assertLess(position, command.index("bash"))
        self.assertEqual(result["dependency_sources"]["uv_default_index"], index)

    def test_invalid_uv_default_index_rejected_before_any_mutation(self):
        for value in ("pypi.org/simple", "ftp://mirror/simple", "https://user:pw@mirror/simple",
                      "https://mirror/simple extra"):
            with self.subTest(value=value):
                os.environ[UV_DEFAULT_INDEX_ENV] = value
                with self.assertRaises(ValueError):
                    self.run_verifier()
                self.assertFalse(self.output.exists())
                self.assertEqual(self.fixture.calls, [])
        self.assertIsNone(verifier_uv_default_index({}))
        self.assertEqual(verifier_uv_default_index({UV_DEFAULT_INDEX_ENV: " https://idx.example/simple "}),
                         "https://idx.example/simple")

    def env_overrides(self, command):
        return [command[index + 1] for index, arg in enumerate(command[:-1]) if arg == "-e"]

    def test_image_default_path_mode_passes_no_path_or_library_override(self):
        for value in (None, "", "  ", "image_default", " image_default "):
            with self.subTest(value=value):
                if value is None:
                    os.environ.pop(PATH_MODE_ENV, None)
                else:
                    os.environ[PATH_MODE_ENV] = value
                self.fixture.calls.clear()
                if self.output.exists():
                    shutil.rmtree(self.output)
                result = self.run_verifier()
                self.assertEqual(result["status"], "pass")
                command = self.verifier_command()
                overrides = self.env_overrides(command)
                self.assertEqual(overrides, ["UV_DOWNLOAD_URL=file:///opt/fusion-verifier/uv-0.9.5"])
                self.assertFalse(any(arg.startswith(("PATH=", "LD_LIBRARY_PATH=")) for arg in overrides))
                self.assertNotIn("fusion-harness-python", " ".join(command))
                sources = result["dependency_sources"]
                self.assertEqual(sources["path_mode"], "image_default")
                self.assertEqual(sources["path_mode_env"], PATH_MODE_ENV)
                self.assertIsNone(sources["path_override"])
                self.assertIsNone(sources["ld_library_path_override"])
                self.assertEqual(json.loads((self.output / "result.json").read_text())
                                 ["dependency_sources"]["path_mode"], "image_default")

    def test_harness_python_first_reproduces_former_workaround_exactly(self):
        os.environ[PATH_MODE_ENV] = "harness_python_first"
        result = self.run_verifier()
        command = self.verifier_command()
        overrides = self.env_overrides(command)
        self.assertEqual(overrides, ["UV_DOWNLOAD_URL=file:///opt/fusion-verifier/uv-0.9.5",
                                     HARNESS_LD_LIBRARY_PATH, HARNESS_PATH])
        # Same argument order as the former hard-coded command: env, container, timeout, test.sh.
        self.assertEqual(command[command.index(HARNESS_PATH) + 1], "branch-1")
        sources = result["dependency_sources"]
        self.assertEqual(sources["path_mode"], "harness_python_first")
        self.assertEqual(sources["path_override"], HARNESS_PATH.split("=", 1)[1])
        self.assertEqual(sources["ld_library_path_override"], HARNESS_LD_LIBRARY_PATH.split("=", 1)[1])

    def test_path_mode_composes_with_configured_uv_index(self):
        os.environ[PATH_MODE_ENV] = "harness_python_first"
        os.environ[UV_DEFAULT_INDEX_ENV] = "https://pypi.org/simple"
        self.run_verifier()
        self.assertEqual(self.env_overrides(self.verifier_command()),
                         ["UV_DOWNLOAD_URL=file:///opt/fusion-verifier/uv-0.9.5",
                          "UV_DEFAULT_INDEX=https://pypi.org/simple", HARNESS_LD_LIBRARY_PATH, HARNESS_PATH])

    def test_invalid_path_mode_rejected_before_any_mutation(self):
        for value in ("harness", "IMAGE_DEFAULT", "image_default,harness_python_first", "/usr/bin"):
            with self.subTest(value=value):
                os.environ[PATH_MODE_ENV] = value
                with self.assertRaises(ValueError):
                    self.run_verifier()
                self.assertFalse(self.output.exists())
                self.assertEqual(self.fixture.calls, [])
        self.assertEqual(verifier_path_mode({}), "image_default")
        self.assertEqual(verifier_path_mode({PATH_MODE_ENV: "harness_python_first"}), "harness_python_first")

    def test_real_failed_tests_remain_official_failure_not_infrastructure(self):
        self.fixture.reward = "0\n"
        self.fixture.report = ctrf(["passed", "failed", "passed"])
        result = self.run_verifier()
        self.assertEqual(result["status"], "fail")
        self.assertEqual(result["reward"], 0)
        self.assertEqual(result["failed_tests"], 1)

    def test_failed_dependency_bootstrap_with_reward_zero_is_not_task_fail(self):
        self.fixture.reward, self.fixture.report = "0\n", None
        result = self.run_verifier()
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertIsNone(result["reward"])
        self.assertEqual((self.output / "raw" / "reward.txt").read_text(), "0\n")

    def test_missing_reward_not_fabricated_zero(self):
        self.fixture.reward = None
        result = self.run_verifier()
        self.assertEqual(result["status"], "unscored")
        self.assertIsNone(result["reward"])

    def test_none_bridge_none_transition_has_no_global_network_mutation(self):
        result = self.run_verifier()
        network_commands = [args[1:] for args, _ in self.fixture.calls if args[1] == "network"]
        self.assertEqual(network_commands, [["network", "inspect", "bridge"],
            ["network", "disconnect", "none", "branch-1"],
            ["network", "connect", "bridge", "branch-1"],
            ["network", "disconnect", "bridge", "branch-1"],
            ["network", "connect", "none", "branch-1"]])
        self.assertTrue(result["network_restored"])
        self.assertEqual(self.fixture.container["NetworkSettings"]["Networks"], {"none": {}})

    def test_network_failure_reconnects_none_without_running_verifier(self):
        self.fixture.fail_connect = True
        result = self.run_verifier()
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertIsNone(result["reward"])
        self.assertTrue(result["network_restored"])
        self.assertFalse(any("/tests/test.sh" in args for args, _ in self.fixture.calls))

    def test_container_time_limit_preserves_partial_artifacts_but_no_reward(self):
        self.fixture.exit_code = 124
        result = self.run_verifier(timeout=2)
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["reward"])
        self.assertTrue((self.output / "raw" / "ctrf.json").exists())
        self.assertTrue(result["network_restored"])

    def test_transport_timeout_stops_only_owned_completed_branch(self):
        self.fixture.host_timeout = True
        result = self.run_verifier(timeout=2)
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["reward"])
        stops = [args for args, _ in self.fixture.calls if args[1:3] == ["container", "stop"]]
        self.assertEqual(stops, [["docker", "container", "stop", "--time", "5", "branch-1"]])
        self.assertEqual((self.output / "stdout.txt").read_text(), "started\n")
        self.assertTrue(result["network_restored"])

    def test_stale_score_or_tests_refused_without_overwriting_them(self):
        self.fixture.stale = True
        result = self.run_verifier()
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertIsNone(result["reward"])
        self.assertIsNone(self.fixture.copied_tests)
        self.assertFalse(any(args[1] == "network" for args, _ in self.fixture.calls))

    def test_unowned_or_network_attached_container_rejected_before_mutation(self):
        self.fixture.container["Config"]["Labels"][OWNER_LABEL] = str(uuid4())
        with self.assertRaises(SandboxError):
            self.run_verifier()
        self.assertFalse(self.output.exists())
        self.fixture.container["Config"]["Labels"][OWNER_LABEL] = self.run_id
        self.fixture.container["NetworkSettings"]["Networks"] = {"bridge": {}}
        with self.assertRaises(SandboxError):
            self.run_verifier()
        self.assertFalse(self.output.exists())

    def test_output_not_overwritten_and_original_task_required(self):
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            self.run_verifier()
        with self.assertRaises(ValueError):
            run_official_verifier(self.docker, "branch-1", self.root / "missing", self.root / "unused")

    def test_incomplete_inconsistent_or_empty_ctrf_never_becomes_success(self):
        raw = self.root / "artifacts"
        raw.mkdir()
        (raw / "reward.txt").write_text("0\n")
        cases = [ctrf([]), ctrf(["skipped"]), ctrf(["passed"]), ctrf(["failed"])]
        cases[-1]["results"]["summary"]["tests"] = 9
        for case in cases:
            with self.subTest(case=case):
                (raw / "ctrf.json").write_text(json.dumps(case))
                result = classify_official_artifacts(raw)
                self.assertEqual(result["status"], "infrastructure_error")
                self.assertIsNone(result["reward"])

    def test_raw_artifact_failure_still_saves_a_missing_result(self):
        self.fixture.fail_artifacts = True
        result = self.run_verifier()
        self.assertEqual(result["status"], "infrastructure_error")
        self.assertIsNone(result["reward"])
        self.assertTrue((self.output / "result.json").exists())
        self.assertTrue(result["network_restored"])

    def test_copied_score_symlink_is_not_followed(self):
        raw = self.root / "artifacts"
        raw.mkdir()
        (raw / "reward.txt").symlink_to(self.task / "tests" / "fixture.json")
        result = classify_official_artifacts(raw)
        self.assertEqual(result["reason"], "score_artifact_is_symlink")
        self.assertIsNone(result["reward"])


if __name__ == "__main__":
    unittest.main()
