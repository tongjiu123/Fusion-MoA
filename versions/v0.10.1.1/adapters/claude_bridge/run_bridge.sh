#!/usr/bin/env bash
set -euo pipefail
bridge_root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export PYTHONPATH="$bridge_root${PYTHONPATH:+:$PYTHONPATH}"
export FUSION_TERMINAL_COMPAT=1
exec litellm --config "$bridge_root/litellm.yaml" --host 127.0.0.1 --port "${FUSION_BRIDGE_PORT:-19127}"
