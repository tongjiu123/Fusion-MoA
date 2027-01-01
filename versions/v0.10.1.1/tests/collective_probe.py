"""Run the local orchestrator with its defaults or an explicit observer mode."""

from __future__ import annotations

import argparse
import asyncio
from functools import partial
import json
from pathlib import Path
import socket
import sys
import tempfile
from types import SimpleNamespace


def forbid_network(*args, **kwargs):
    raise AssertionError("Collective probes are offline; use MockTransport")


async def main(root: Path, mode: str):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from core_parity_probe import SCENARIOS, run_scenario

    sys.path.insert(0, str(root))
    import httpx
    from v0948_next import gateway_integration, task_identity

    imported = Path(gateway_integration.__file__).resolve()
    if not imported.is_relative_to(root):
        raise AssertionError(f"wrong checkout imported: {imported}")
    socket.create_connection = forbid_network
    socket.socket.connect = forbid_network
    constructor = gateway_integration.GenericMOAOrchestrator
    if mode != "baseline":
        constructor = partial(constructor, coordination_mode=mode)
    runtime = SimpleNamespace(
        GenericMOAOrchestrator=constructor,
        ModelEndpoint=gateway_integration.ModelEndpoint,
        resolve_task_identity=task_identity.resolve_task_identity,
    )
    scenarios, observations = {}, {}
    with tempfile.TemporaryDirectory(prefix="fusion-collective-probe-") as temporary:
        directory = Path(temporary)
        for name in SCENARIOS:
            scenarios[name] = await run_scenario(name, runtime, httpx, directory)
            path = directory / f"{name}.collective.jsonl"
            observations[name] = ([json.loads(line) for line in path.read_text().splitlines()]
                                  if path.exists() else [])
    import v0948_next
    return {"imported_runtime": str(imported), "runtime_version": getattr(v0948_next, "VERSION", None),
            "scenarios": scenarios, "observations": observations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--mode", choices=("baseline", "off", "shadow"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(asyncio.run(main(args.root.resolve(), args.mode)), ensure_ascii=False)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
