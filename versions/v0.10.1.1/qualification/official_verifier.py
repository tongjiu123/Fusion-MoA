"""Run unchanged task tests after Agent exit in one owned B1 container.

The caller must end Agent execution before calling this helper. This is not an
Agent runner or a replacement scorer: reward.txt remains the scoring source,
with CTRF evidence required to distinguish actual tests from failed bootstrap.
Only this container temporarily joins the existing default Docker bridge.
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlsplit

from qualification.docker_sandbox import OwnedDocker, SandboxError

# Optional Python package index for the original test.sh's uv/uvx. Unset or
# empty means no UV_DEFAULT_INDEX is passed and uv uses its own default index.
UV_DEFAULT_INDEX_ENV = "FUSION_VERIFIER_UV_DEFAULT_INDEX"

# Which interpreter environment the original test.sh sees.
#   image_default (default): no PATH and no LD_LIBRARY_PATH override; test.sh
#     runs with the image's own environment (and sources ~/.local/bin/env for
#     uv itself), as in the official harness. pip/pytest/python in test.sh are the image's own.
#   harness_python_first: the copied Python is first on PATH, so `uvx -p 3.13`
#     finds it instead of downloading a managed CPython. It also captures
#     bare pip/pytest/python, so pip-based test.sh files run in the wrong
#     interpreter under this mode.
PATH_MODE_ENV = "FUSION_VERIFIER_PATH_MODE"
PATH_MODES = ("image_default", "harness_python_first")
DEFAULT_PATH_MODE = "image_default"
HARNESS_PYTHON_FIRST_ENV = (
    ("LD_LIBRARY_PATH", "/opt/fusion-harness-python/lib"),
    ("PATH", "/opt/fusion-harness-python/bin:/root/.local/bin:/opt/fusion-node/bin:"
             "/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin"),
)


def verifier_path_mode(environ=None):
    """Return the configured PATH mode; unset or empty means image_default."""
    value = (os.environ if environ is None else environ).get(PATH_MODE_ENV)
    if value is None or not value.strip():
        return DEFAULT_PATH_MODE
    value = value.strip()
    if value not in PATH_MODES:
        raise ValueError(f"{PATH_MODE_ENV} must be one of {PATH_MODES}, not {value!r}")
    return value


def verifier_path_env(mode):
    """docker exec -e overrides for a PATH mode ([] leaves the image environment)."""
    if mode == "image_default":
        return []
    if mode == "harness_python_first":
        return [argument for name, value in HARNESS_PYTHON_FIRST_ENV for argument in ("-e", f"{name}={value}")]
    raise ValueError(f"unknown verifier PATH mode {mode!r}")


def verifier_uv_default_index(environ=None):
    """Return the configured index URL, or None to leave uv's default untouched."""
    value = (os.environ if environ is None else environ).get(UV_DEFAULT_INDEX_ENV)
    if value is None or not value.strip():
        return None
    value = value.strip()
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or any(character.isspace() for character in value)
            or parsed.username is not None or parsed.password is not None or parsed.fragment):
        raise ValueError(f"{UV_DEFAULT_INDEX_ENV} must be an http(s) index URL without credentials")
    return value


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def classify_official_artifacts(directory):
    """Require a real, complete CTRF test run; missing labels are never zero."""
    directory = Path(directory)
    reward_path, ctrf_path = directory / "reward.txt", directory / "ctrf.json"
    if reward_path.is_symlink() or ctrf_path.is_symlink():
        return {"status": "infrastructure_error", "reward": None,
                "reason": "score_artifact_is_symlink"}
    if not reward_path.is_file():
        return {"status": "unscored", "reward": None, "reason": "missing_reward"}
    try:
        raw_reward = reward_path.read_text().strip()
        if raw_reward not in ("0", "1"):
            raise ValueError("reward must be exactly zero or one")
        reward = int(raw_reward)
        report = json.loads(ctrf_path.read_text())
        results = report["results"]
        tests, summary = results["tests"], results["summary"]
        if not isinstance(tests, list) or not tests:
            raise ValueError("no actual test results")
        names = [test["name"] for test in tests]
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError("missing or duplicate test identifiers")
        counts = Counter(test["status"] for test in tests)
        if set(counts) - {"passed", "failed"}:
            raise ValueError("tests are incomplete, skipped, or unclassified")
        if type(summary.get("tests")) is not int or summary["tests"] != len(tests):
            raise ValueError("CTRF test count mismatch")
        for key in ("passed", "failed", "skipped", "pending", "other"):
            if type(summary.get(key)) is not int or summary[key] != counts.get(key, 0):
                raise ValueError("CTRF summary mismatch")
        if reward != int(counts.get("failed", 0) == 0):
            raise ValueError("reward and CTRF outcome disagree")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "infrastructure_error", "reward": None,
                "reason": "unverified_test_execution", "detail": str(error)}
    return {"status": "pass" if reward else "fail", "reward": reward,
            "reason": "original_reward_with_complete_ctrf", "test_count": len(tests),
            "passed_tests": counts.get("passed", 0), "failed_tests": counts.get("failed", 0)}


def run_official_verifier(docker: OwnedDocker, container, task_dir, output_dir, timeout=900,
                          *, dependencies=Path("verifier-deps")):
    """Copy original tests only after Agent exit, execute and retain raw artifacts.

    The task container must be owned, running, mount-free and network=none. All
    tests and test.sh are copied unchanged. Dependency installation is performed
    only by original test.sh; no alternative install/scoring path is substituted.
    Result costs include wall time only, never invented token or GPU estimates.
    """
    if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise ValueError("timeout must be positive and finite")
    task_dir, output_dir = Path(task_dir).resolve(), Path(output_dir)
    tests = task_dir / "tests"
    if not tests.is_dir() or not (tests / "test.sh").is_file():
        raise ValueError("original task tests/test.sh is required")
    uv_default_index = verifier_uv_default_index()
    path_mode = verifier_path_mode()
    path_env = verifier_path_env(path_mode)
    source = docker.inspect(container)
    docker._isolated(source)
    if not source.get("State", {}).get("Running") or source["State"].get("Paused"):
        raise SandboxError("Verifier requires a running, unpaused owned container after Agent exit")
    networks = source.get("NetworkSettings", {}).get("Networks", {})
    if set(networks) != {"none"}:
        raise SandboxError("unexpected container networks before Verifier")
    workdir = source["Config"].get("WorkingDir")
    if not workdir or workdir == "/":
        raise SandboxError("original image working directory is required")
    output_dir.mkdir(parents=True, exist_ok=False, mode=0o700)
    started = time.monotonic()
    result = {"schema_version": "fusion.b1.official_verifier.v1", "container_id": source["Id"],
              "task_directory": str(task_dir), "working_directory": workdir,
              "status": "unscored", "reward": None, "reason": "not_started",
              "command": ["bash", "/tests/test.sh"], "timeout_seconds": timeout,
              "exit_code": None, "generation_tokens": None, "gpu_seconds": None,
              "network_restored": True, "errors": []}
    result["dependency_sources"] = {
        "uv_0_9_5_artifact": "file:///opt/fusion-verifier/uv-0.9.5",
        # null: UV_DEFAULT_INDEX was not passed; uv used its own default index.
        "uv_default_index": uv_default_index,
        "uv_default_index_env": UV_DEFAULT_INDEX_ENV,
        # image_default: test.sh saw the image's own PATH/LD_LIBRARY_PATH (null overrides).
        "path_mode": path_mode,
        "path_mode_env": PATH_MODE_ENV,
        "path_override": dict(HARNESS_PYTHON_FIRST_ENV)["PATH"] if path_mode == "harness_python_first" else None,
        "ld_library_path_override": (dict(HARNESS_PYTHON_FIRST_ENV)["LD_LIBRARY_PATH"]
                                     if path_mode == "harness_python_first" else None),
        "official_test_script_changed": False,
    }
    index_env = ["-e", "UV_DEFAULT_INDEX=" + uv_default_index] if uv_default_index else []
    stdout, stderr = "", ""
    detached_none = False
    verifier_started = False
    verifier_wall = None
    try:
        # Never allow stale rewards or an Agent-created tests directory to pass.
        fresh = docker._call("container", "exec", "--user", "0", "--workdir", workdir,
            source["Id"], "bash", "-c",
            "test ! -e /tests && test ! -L /tests && "
            "test ! -L /logs/verifier && "
            "test ! -e /logs/verifier/reward.txt && test ! -L /logs/verifier/reward.txt && "
            "test ! -e /logs/verifier/ctrf.json && test ! -L /logs/verifier/ctrf.json && "
            "mkdir -p /logs/verifier", check=False)
        if fresh.returncode:
            raise SandboxError("preexisting tests/reward/CTRF or unusable verifier directory")
        # Supply the pinned verifier tools only after the Agent exits.
        docker._call("container", "exec", source["Id"], "mkdir", "-p",
                     "/opt/fusion-verifier", "/root/.local")
        docker._call("container", "cp", str(dependencies / "uv-0.9.5"),
                     f'{source["Id"]}:/opt/fusion-verifier/')
        docker._call("container", "cp", str(dependencies / "bin"),
                     f'{source["Id"]}:/root/.local/')
        docker._call("container", "cp", str(tests), f'{source["Id"]}:/tests')
        bridge = docker._object("network", "bridge")
        if bridge.get("Driver") != "bridge":
            raise SandboxError("existing default bridge is not a Docker bridge network")
        docker._call("network", "disconnect", "none", source["Id"])
        detached_none = True
        docker._call("network", "connect", "bridge", source["Id"])
        verifier_started = True
        verifier_start = time.monotonic()
        try:
            response = docker._call("container", "exec", "--user", "0", "--workdir", workdir,
                "-e", "UV_DOWNLOAD_URL=file:///opt/fusion-verifier/uv-0.9.5",
                *index_env,
                *path_env,
                source["Id"], "timeout", "--signal=TERM", "--kill-after=5s", f"{timeout:g}s",
                "bash", "/tests/test.sh", timeout=timeout + 20, check=False)
            stdout, stderr = response.stdout, response.stderr
            result["exit_code"] = response.returncode
            if response.returncode == 124 or (response.returncode == 137
                                              and time.monotonic() - verifier_start >= timeout):
                result.update(status="timeout", reason="official_verifier_time_limit")
            elif response.returncode != 0:
                result.update(status="infrastructure_error", reason="verifier_process_error")
        except subprocess.TimeoutExpired as error:
            stdout, stderr = _text(error.stdout), _text(error.stderr)
            result.update(status="timeout", reason="docker_exec_transport_time_limit")
            # Closing docker exec does not stop its container-side child. This
            # container belongs solely to the completed branch; stop only it.
            docker._call("container", "stop", "--time", "5", source["Id"], timeout=20)
        finally:
            verifier_wall = time.monotonic() - verifier_start
    except (OSError, ValueError, SandboxError, subprocess.SubprocessError) as error:
        if result["status"] != "timeout":
            result.update(status="infrastructure_error", reason="verifier_setup_or_transport_error")
        result["errors"].append(str(error))
    finally:
        if detached_none:
            try:
                current = docker.inspect(source["Id"])
                attached = current.get("NetworkSettings", {}).get("Networks", {})
                if "bridge" in attached:
                    docker._call("network", "disconnect", "bridge", source["Id"])
                current = docker.inspect(source["Id"])
                if "none" not in current.get("NetworkSettings", {}).get("Networks", {}):
                    docker._call("network", "connect", "none", source["Id"])
                final = docker.inspect(source["Id"])
                result["network_restored"] = set(final.get("NetworkSettings", {}).get("Networks", {})) == {"none"}
            except (OSError, ValueError, SandboxError, subprocess.SubprocessError) as error:
                result["network_restored"] = False
                result["errors"].append("network restoration: " + str(error))
            if not result["network_restored"]:
                result.update(status="infrastructure_error", reason="network_restoration_failed", reward=None)
        for name, content in (("stdout.txt", stdout), ("stderr.txt", stderr)):
            path = output_dir / name
            path.write_text(_text(content))
            path.chmod(0o600)
        raw = output_dir / "raw"
        raw.mkdir(mode=0o700)
        try:
            copy = docker._call("container", "cp", f'{source["Id"]}:/logs/verifier/.', str(raw), check=False)
            if copy.returncode:
                raise SandboxError(_text(copy.stderr))
        except (OSError, SandboxError, subprocess.SubprocessError) as error:
            result["errors"].append("raw verifier artifacts unavailable: " + str(error))
            if result["status"] == "unscored":
                result.update(status="infrastructure_error", reason="artifact_collection_failed")
        if verifier_started and result["status"] == "unscored":
            result.update(classify_official_artifacts(raw))
        result["verifier_wall_seconds"] = verifier_wall
        result["wall_seconds"] = time.monotonic() - started
        report = output_dir / "result.json"
        report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        report.chmod(0o600)
    return result
