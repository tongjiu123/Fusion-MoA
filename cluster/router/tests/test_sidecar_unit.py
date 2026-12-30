"""Check the actual disaster recovery service file, without starting a daemon."""
import configparser
from pathlib import Path
import unittest


class SidecarUnitTest(unittest.TestCase):
    def test_independent_service(self):
        unit = configparser.ConfigParser(strict=False, interpolation=None)
        path = Path(__file__).resolve().parents[2] / "ops/systemd/fusion-over1m-sidecar.service.template"
        self.assertEqual(unit.read(path), [str(path)])
        self.assertEqual(unit["Unit"]["StartLimitIntervalSec"], "60")
        self.assertEqual(unit["Unit"]["StartLimitBurst"], "5")
        service = unit["Service"]
        self.assertEqual(service["User"], "fusion")
        self.assertEqual(service["Restart"], "on-failure")
        self.assertEqual(service["RestartSec"], "5")
        self.assertEqual(service["MemoryMax"], "8G")
        self.assertEqual(service["Nice"], "15")
        self.assertEqual(service["CPUQuota"], "200%")
        self.assertEqual(service["IOSchedulingClass"], "idle")
        self.assertEqual(service["OOMScoreAdjust"], "500")
        self.assertTrue(service["ExecStart"].endswith("-m over1m_sidecar.server"))
        root = Path(service["WorkingDirectory"]).parent
        for key in ("StandardOutput", "StandardError"):
            self.assertEqual(service[key], "journal")
        env = dict(line.removeprefix("Environment=").split("=", 1)
                   for line in path.read_text().splitlines() if line.startswith("Environment="))
        self.assertEqual(env["OVER1M_UPSTREAM_API_KEY_FILE"], str(root / ".shim-upstream-key"))
        self.assertEqual(env["OVER1M_UPSTREAM_BASE_URL"], "http://127.0.0.1:18043/v1")
        for key, value in (("ENABLE_PLUGINS", "0"), ("DISABLE_MOA", "1"),
                           ("MAX_FANOUT", "4"), ("MAX_CONCURRENT", "4"), ("DEADLINE_SECONDS", "300")):
            self.assertEqual(env["OVER1M_" + key], value)
        self.assertEqual(unit["Install"]["WantedBy"], "multi-user.target")
