import __future__
import ast
import contextlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock

from cluster.router.remote_engine_prober import FAILS, OKS, PROBER_SENTINEL, Prober


ROOT = Path(__file__).resolve().parents[1]


def workspace_source(relative_path):
    return ROOT.parent / relative_path


OPS = workspace_source("ops/ops.sh").read_text(encoding="utf-8")


class TempDirectoryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def run_bash(self, source, *args, env=None):
        return subprocess.run(
            ["bash", "-c", 'python3() { "$AUDIT_PYTHON" "$@"; }\n' + source, "audit-test", *args],
            cwd=self.directory,
            env={**(env or os.environ), "AUDIT_PYTHON": sys.executable},
            capture_output=True,
            text=True,
            timeout=15,
        )


class ProberOwnershipTests(TempDirectoryTest):
    peers = {"node1-a": ("127.0.0.1", 19390)}

    def setUp(self):
        super().setUp()
        self.flag = self.directory / "DRAIN-node1-a"
        logs = contextlib.redirect_stdout(io.StringIO())
        logs.__enter__()
        self.addCleanup(logs.__exit__, None, None, None)

    def prober(self):
        return Prober(self.directory, self.peers)

    def step(self, prober, healthy, count):
        for _ in range(count):
            prober.step({"node1-a": healthy})

    def test_restarted_prober_adopts_and_removes_its_drain_after_recovery(self):
        self.step(self.prober(), False, FAILS)
        self.assertEqual(self.flag.read_bytes(), b"prober-auto\n")

        restarted = self.prober()
        info = self.flag.stat()
        self.assertEqual(restarted.mine, {"node1-a"})
        self.assertEqual(restarted._identities["node1-a"], (info.st_dev, info.st_ino))
        self.step(restarted, True, OKS - 1)
        self.assertTrue(self.flag.exists())
        self.step(restarted, True, 1)
        self.assertFalse(self.flag.exists())

    def test_existing_manual_and_nonexact_flags_are_preserved(self):
        for flag_contents in (b"", b"prober-auto", b"prober-auto\r\n", b"prober-auto\n" + b" " * 64):
            with self.subTest(flag_contents=flag_contents):
                self.flag.write_bytes(flag_contents)
                prober = self.prober()
                self.assertEqual(prober.mine, set())
                self.step(prober, False, FAILS)
                self.step(prober, True, OKS)
                self.assertEqual(self.flag.read_bytes(), flag_contents)

    def test_content_change_on_original_inode_prevents_removal(self):
        prober = self.prober()
        self.step(prober, False, FAILS)
        inode = self.flag.stat().st_ino
        self.flag.write_bytes(b"")
        self.assertEqual(self.flag.stat().st_ino, inode)
        self.step(prober, True, OKS)
        self.assertTrue(self.flag.exists())

    def test_replacement_with_identical_content_prevents_removal(self):
        prober = self.prober()
        self.step(prober, False, FAILS)
        replacement = self.directory / "replacement"
        replacement.write_text(PROBER_SENTINEL, encoding="ascii")
        self.assertNotEqual(replacement.stat().st_ino, self.flag.stat().st_ino)
        replacement.replace(self.flag)
        self.step(prober, True, OKS)
        self.assertEqual(self.flag.read_bytes(), b"prober-auto\n")


def ops_function(name):
    # Load just the production helper, without host identification or command dispatch.
    match = re.search(
        rf"^{re.escape(name)}\(\) (?:\{{\n[\s\S]*?^\}}|\(\n[\s\S]*?^\)|[^\n]+)$",
        OPS,
        re.MULTILINE,
    )
    return match.group()


class OpsDrainTests(TempDirectoryTest):
    def require_manual_flag(self, peer, running):
        functions = "\n".join(ops_function(name) for name in ("die", "drain_path", "require_manual_flag"))
        return self.run_bash(
            functions + '\nD=$PWD\nprober_state=$2\n'
            + 'prober_pids() { [ "$prober_state" = running ]; }\nrequire_manual_flag "$1"',
            peer,
            running,
        )

    def test_primary_auto_drains_are_rejected_even_without_running_prober(self):
        for peer in ("node1-a", "node2-a"):
            with self.subTest(peer=peer):
                (self.directory / ("DRAIN-" + peer)).write_text(PROBER_SENTINEL, encoding="ascii")
                result = self.require_manual_flag(peer, "stopped")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(peer, result.stderr)

    def test_empty_flag_remains_manual_when_the_log_shows_no_current_drain(self):
        (self.directory / "DRAIN-node1-a").touch()
        (self.directory / "prober.log").write_text(
            '{"event":"drain","peer":"node1-a"}\n{"event":"start"}\n', encoding="utf-8"
        )
        result = self.require_manual_flag("node1-a", "running")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_log_can_still_protect_primary_drains(self):
        (self.directory / "DRAIN-node2-a").touch()
        (self.directory / "prober.log").write_text(
            '{"event":"start"}\n{"event":"drain","peer":"node2-a"}\n', encoding="utf-8"
        )
        result = self.require_manual_flag("node2-a", "running")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("node2-a", result.stderr)


class OpsRouterTests(TempDirectoryTest):
    def setUp(self):
        super().setUp()
        (self.directory / "cluster" / "router").mkdir(parents=True)
        launcher = self.directory / "nohup"
        launcher.write_text(
            '#!/bin/bash\nprintf "%s %s\\n" "$$" "$MALLOC_ARENA_MAX" > "$D/new-router"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)

    def reload(self, failure):
        for name in ("new-router", "signals", "handover"):
            path = self.directory / name
            if path.exists():
                path.unlink()
        functions = "\n".join(ops_function(name) for name in ("die", "router_reload"))
        result = self.run_bash(
            functions + r'''
export D=$PWD
PORT=18043
CONFIG=$D/backup_router.json
export PATH="$D:$PATH"
failure=$1
old_pid=100
say() { :; }
ask() { :; }
sleep() {
  if [ "$1" = 4 ]; then
    for _ in {1..100}; do
      [ -s "$D/new-router" ] && return
      /bin/sleep 0.01
    done
  elif [ "$1" = 5 ]; then
    SECONDS=$((SECONDS + 600))
  fi
}
rlisten() {
  if [ ! -s "$D/new-router" ] || [ -e "$D/handover" ]; then
    printf '1\n'
  else
    [ "$failure" != listeners ] || return 1
    printf '2\n'
  fi
}
rpid() {
  if [ ! -s "$D/new-router" ]; then
    printf '%s\n' "$old_pid"
    return
  fi
  read -r new_pid _ < "$D/new-router"
  case "$failure" in
    missing_old) printf '999 %s\n' "$new_pid" ;;
    wrong_new) printf '%s 999\n' "$old_pid" ;;
    *)
      if [ -e "$D/handover" ]; then printf '%s\n' "$new_pid"
      else printf '%s %s\n' "$old_pid" "$new_pid"; fi ;;
  esac
}
health_code() { if [ "$failure" = health ]; then echo 503; else echo 200; fi; }
awk() {
  case "$failure" in
    status) return 1 ;;
    connections|timeout) echo 0000 ;;
    *) echo 4000 ;;
  esac
}
rconn() { [ "$failure" != connections ] || return 1; echo 1; }
kill() {
  printf '%s\n' "$*" >> "$D/signals"
  if [ "$1" = -TERM ]; then
    [ "$failure" != signal ] || return 1
    touch "$D/handover"
  fi
}
router_models() { if [ "$failure" = models ]; then echo 503; else echo 200; fi; }
router_curl() { printf 'data: [DONE]\n'; }
router_reload
''',
            failure,
        )
        new_pid, arenas = (self.directory / "new-router").read_text().split()
        self.assertEqual(arenas, "4")
        signals = (self.directory / "signals").read_text().splitlines()
        return result, new_pid, signals

    def test_prehandover_failures_kill_new_router(self):
        failures = ("listeners", "missing_old", "wrong_new", "health", "status", "connections", "timeout", "signal")
        for failure in failures:
            with self.subTest(failure=failure):
                result, new_pid, signals = self.reload(failure)
                self.assertEqual(result.returncode, 1, result.stderr)
                expected = ["-TERM 100"] if failure == "signal" else []
                self.assertEqual(signals, expected + [new_pid])

    def test_success_and_posthandover_failure_leave_new_router_running(self):
        for failure, code in (("none", 0), ("models", 1)):
            with self.subTest(failure=failure):
                result, _, signals = self.reload(failure)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertEqual(signals, ["-TERM 100"])


class LauncherTests(TempDirectoryTest):
    def setUp(self):
        super().setUp()
        docker = self.directory / "docker"
        docker.write_text(
            '#!/bin/bash\n[ "$1" != inspect ] || exit 1\n'
            'exec "$AUDIT_PYTHON" -c \'import json, sys; print(json.dumps(sys.argv[1:]))\' "$@"\n',
            encoding="utf-8",
        )
        docker.chmod(0o755)

    def launch(self, script, *args):
        source = workspace_source(script).read_text()
        result = self.run_bash(
            source,
            *args,
            env={
                **os.environ,
                "VLLM_API_KEY": "fixture-key",
                "ENGINE_BASE": str(self.directory), "ENGINE_IMAGE": "example",
                "PATH": str(self.directory) + os.pathsep + os.environ["PATH"],
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("[")]

    def check_vllm_payload(self, command, host, log):
        payload = command[-1]
        args = shlex.split(payload.replace("\\\n", " "))
        for name, value in (
            ("--host", host),
            ("--gpu-memory-utilization", "0.84"),
            ("--distributed-timeout-seconds", "120"),
            ("--limit-mm-per-prompt", '{"image":32,"video":1}'),
        ):
            self.assertEqual(args[args.index(name) + 1], value)
        for setting in (
            "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=180",
            "TORCH_NCCL_ASYNC_ERROR_HANDLING=1",
            "TORCH_NCCL_DUMP_ON_TIMEOUT=0",
            "TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC=5000",
            "TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=60",
        ):
            self.assertIn(("-e", setting), zip(command, command[1:]))
        self.assertEqual(args[-3:], [">>", log, "2>&1"])

    def test_local_launchers_bind_each_host_and_append_logs(self):
        for host, bind, lanes in (("node1", "127.0.0.1", "ab"), ("node2", "127.0.0.1", "ab")):
            with self.subTest(host=host):
                calls = self.launch("engine_patches/launch_local_tp2.sh.template", host, "all")
                runs = [args for args in calls if args[0] == "run"]
                self.assertEqual(len(runs), len(lanes))
                for run, lane in zip(runs, lanes):
                    name = f"fusion-d12-{host}-qwen4-{lane}"
                    self.assertIn(name, run)
                    self.check_vllm_payload(run, bind, f"/models/logs/{name}.log")

    def test_prod_all_stops_each_engine_before_removing_it(self):
        calls = self.launch("engine_patches/launch_multi_tp2.sh.template", "all")
        runs = [args for args in calls if args[0] == "run"]
        self.assertEqual(len(runs), 4)
        for run, lane, port in zip(runs, "abcd", (19390, 19400, 19410, 19420)):
            name = f"qwen4-prod-{lane}"
            self.assertLess(calls.index(["stop", "-t", "20", name]), calls.index(["rm", "-f", name]))
            self.assertIn(name, run)
            self.check_vllm_payload(run, "127.0.0.1", f"/models/logs/qwen4_prod_{port}.log")

class W8A8LinearPatchTests(unittest.TestCase):
    def setUp(self):
        path = workspace_source("engine_patches/patch/w8a8_linear.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        kernel = next(node for node in tree.body if getattr(node, "name", None) == "FLW8A8DynamicLinearKernel")
        apply_weights = next(node for node in kernel.body if getattr(node, "name", None) == "apply_weights")
        self.functional = SimpleNamespace(linear=Mock())
        self.torch = SimpleNamespace(
            empty=Mock(side_effect=lambda shape, **kwargs: SimpleNamespace(shape=shape, **kwargs)),
            _int_mm=Mock(),
            nn=SimpleNamespace(functional=self.functional),
        )
        self.quantize = Mock()
        scope = {"torch": self.torch, "_dynamic_per_token_quant_int8": self.quantize}
        code = compile(
            ast.Module(body=[apply_weights], type_ignores=[]),
            str(path),
            "exec",
            flags=__future__.annotations.compiler_flag,
        )
        exec(code, scope)
        self.apply_weights = scope["apply_weights"]

    def activation(self, shape):
        x = Mock(shape=shape, dtype=object(), device=object())
        x_2d = SimpleNamespace(shape=(math.prod(shape[:-1]), shape[-1]))
        x.reshape.return_value.contiguous.return_value = x_2d
        return x, x_2d

    def test_empty_batch_preserves_shape_dtype_and_device_without_running_kernels(self):
        for shape in ((0, 64), (2, 0, 64), (0, 2, 64)):
            for channels in (16, 17):
                with self.subTest(shape=shape, channels=channels):
                    x, _ = self.activation(shape)
                    weight = SimpleNamespace(shape=(channels, 64))
                    kernel = SimpleNamespace(_get_layer_params=Mock(return_value=(weight, None, None, None, None)))

                    output = self.apply_weights(kernel, object(), x)

                    self.assertEqual(output.shape, (*shape[:-1], channels))
                    self.assertIs(output.dtype, x.dtype)
                    self.assertIs(output.device, x.device)
        self.quantize.assert_not_called()
        self.torch._int_mm.assert_not_called()
        self.functional.linear.assert_not_called()

    def test_nonempty_aligned_batch_quantizes_and_uses_int_mm(self):
        x, x_2d = self.activation((32, 64))
        weight = Mock(shape=(16, 64))
        kernel = SimpleNamespace(_get_layer_params=Mock(return_value=(weight, Mock(), None, None, None)))
        quantized = object()
        self.quantize.return_value = (quantized, Mock())
        raw = MagicMock()
        self.torch._int_mm.return_value = raw
        scaled = raw.float.return_value
        scaled.__mul__.return_value = scaled

        output = self.apply_weights(kernel, object(), x)

        self.quantize.assert_called_once_with(x_2d)
        weight.t.assert_called_once_with()
        self.torch._int_mm.assert_called_once_with(quantized, weight.t.return_value)
        scaled.to.assert_called_once_with(x.dtype)
        scaled.to.return_value.reshape.assert_called_once_with(32, 16)
        self.assertIs(output, scaled.to.return_value.reshape.return_value)
        self.torch.empty.assert_not_called()
        self.functional.linear.assert_not_called()


class RaggedTopKTests(unittest.TestCase):
    def test_valid_negative_infinity_outranks_padding(self):
        path = workspace_source("engine_patches/patch/deterministic_ragged_topk_2m.py")
        tree = ast.parse(path.read_text())
        prefill = next(node for node in tree.body if getattr(node, "name", None) == "_prefill_torch_ragged_topk")

        class RankingChecked(Exception):
            pass

        def where(mask, true, false):
            values = []
            for i, keep in enumerate(mask):
                source = true if keep else false
                values.append(source[i] if isinstance(source, list) else source)
            return values

        def topk(scores, k, **kwargs):
            # Resolve ties in favor of the larger index to expose padded -inf ties.
            indices = sorted(range(len(scores)), key=lambda i: (scores[i], i), reverse=True)[:k]
            self.assertEqual(scores[0], math.inf)  # Valid NaN remains highest.
            self.assertEqual(scores[4:], [-math.inf] * 3)
            self.assertEqual(set(indices), {0, 2, 3})
            raise RankingChecked

        raw = [math.nan, -math.inf, 1.0, -math.inf, 9.0, math.nan, -math.inf]
        logits = SimpleNamespace(shape=(1, len(raw)), device="cpu")
        cols = MagicMock()
        cols.unsqueeze.return_value.__lt__.return_value = [True] * 4 + [False] * 3
        torch = SimpleNamespace(
            arange=Mock(return_value=cols),
            int32=object(),
            float32=object(),
            isnan=lambda _: [math.isnan(value) for value in raw],
            where=lambda mask, true, false: where(mask, true, raw if false is logits else false),
            clamp=lambda values, min: [max(value, min) for value in values],
            finfo=lambda _: SimpleNamespace(min=-float.fromhex("0x1.fffffep127")),
            topk=topk,
        )
        scope = {"torch": torch}
        exec(compile(ast.Module(body=[prefill], type_ignores=[]), str(path), "exec"), scope)
        with self.assertRaises(RankingChecked):
            scope[prefill.name](logits, Mock(), Mock(), 3)


if __name__ == "__main__":
    unittest.main()
