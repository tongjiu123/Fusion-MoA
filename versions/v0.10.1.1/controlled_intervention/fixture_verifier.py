"""Independent synthetic artifact verifier. Knows no model, Memo, or assignment."""

import json
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import time


def main():
    workspace = Path(os.environ["FUSION_WORKSPACE"])
    if (workspace / "slow_verifier").exists():
        time.sleep(30)
    try:
        numbers = json.loads((workspace / "numbers.json").read_text())
        total = int((workspace / "total.txt").read_text())
        with closing(sqlite3.connect(f"file:{workspace / 'state.sqlite'}?mode=ro", uri=True)) as db:
            stored = db.execute("SELECT total FROM result WHERE id=1").fetchone()
            prefix = db.execute("SELECT value FROM prefix WHERE id=1").fetchone()
        passed = (total == sum(numbers) and stored == (sum(numbers),)
                  and prefix == ("completed_before_checkpoint",)
                  and (workspace / "prefix.txt").read_text() == "completed_before_checkpoint")
    except (OSError, ValueError, sqlite3.Error):
        passed = False
    # A result file written by this independent process, not by an LLM.
    with Path(os.environ["FUSION_VERIFIER_RESULT"]).open("x", encoding="utf-8") as output:
        json.dump({"reward": 1.0 if passed else 0.0, "outcome": "pass" if passed else "fail"}, output)


if __name__ == "__main__":
    main()
