#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$root"

# Pass an optional profile path relative to the package root.
exec python3 -B run_profile.py "${1:-config/baseline.environment.template.json}"
