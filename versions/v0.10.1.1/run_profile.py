"""Load an explicit deployment profile, preserving caller environment overrides."""

from __future__ import annotations

import json
import os
from pathlib import Path
import runpy
import sys


def load_profile(path: Path) -> None:
    profile = json.loads(path.read_text(encoding="utf-8"))
    for name, value in profile.items():
        os.environ.setdefault(name, value)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    profile = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "config/baseline.environment.template.json"
    load_profile(profile)
    runpy.run_path(str(root / "fusion_terminal_server_v01001.py"), run_name="__main__")
