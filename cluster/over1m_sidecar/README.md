# Over-1M rescue sidecar

This optional loopback process handles an overflow after the [entrance router](../router/backup_router.py) has established that the native request is too large. It does not extend a model's context window. Retrieval and reduction can miss evidence. Leave rescue off for workloads that require every input token in the final model call.

## Offline checks

Use Python 3.10 or later on Linux or macOS. From the repository root, in a virtual environment, run the following commands.

```bash
python3 -m pip install -r cluster/over1m_sidecar/requirements.txt
python3 -m unittest discover -s cluster/over1m_sidecar/tests -p 'test_*.py' -v
python3 -m cluster.over1m_sidecar.bench_universal_generalization
```

Tests use generated inputs and disposable loopback endpoints. Without Jinja2, five template-rendering tests skip. Leave `OVER1M_TOKENIZER_PATH` unset for generic tests. The synthetic replay uses a scripted model. It measures local planning and checks tool use and prefix stability. `--calibrated` selects larger examples and reports measured document tokens only for exact matches to stored calibration data. No model or KV-cache performance follows from these results. The separate `--live` option sends real requests with a credential over HTTP. Use it only on an isolated, trusted test installation with a compatible dashboard.

## Service

The [systemd template](../ops/systemd/fusion-over1m-sidecar.service.template) assumes a checkout at `/opt/fusion-moa` with its virtual environment in `.venv`. For a foreground check from that checkout, first provision a trusted local `tokenizer.json`, a sibling `chat_template.jinja` and the router service credential. The credential file must be a regular file owned by the service user, mode 0600, with no symlink. The reader accepts either a single key or a JSON object with an `api_keys` array and selects its first entry. Keep credentials out of version control.

```bash
export OVER1M_UPSTREAM_BASE_URL=http://127.0.0.1:18043/v1
export OVER1M_UPSTREAM_API_KEY_FILE=/opt/fusion-moa/.shim-upstream-key
export OVER1M_TOKENIZER_PATH=/opt/fusion-moa/tokenizer.json
export TOKENIZERS_PARALLELISM=false
export OVER1M_ENABLE_PLUGINS=0 OVER1M_DISABLE_MOA=1
export OVER1M_MAX_CONCURRENT=4 OVER1M_MAX_FANOUT=4 OVER1M_DEADLINE_SECONDS=300
cd cluster
../.venv/bin/python3 -B -u -m over1m_sidecar.server
```

The authenticated upstream URL is fixed. The sidecar listens on `127.0.0.1:18049` and trusts local callers. Keep it inaccessible to external clients. Check `/health` for process readiness and `/stats` for active, completed, rejected and error counters. These probes do not test model access. Configure the router's separate `ROUTER_OVER1M_TOKENIZER_PATH` for its pinned vocabulary. The sidecar uses estimates if its own tokenizer path is unset. With a path set, an unverifiable fixed prompt blocks dispatch.

In the standard checkout layout, `OVER1M-RESCUE` in the repository root controls router admission. Only `auto`, `rlm` and `mapreduce` enable it. A missing file or `off` disables new admissions without restarting the router. See [deployment](../../docs/DEPLOYMENT.md) before enabling it.

## Request path

- `OVER1M_ENABLE_PLUGINS=0` selects universal handling. Otherwise the bare configuration starts with the specialized T1 path. Universal planning attempts native reentry after preprocessing, then selects a read-only workspace, map/reduce or both. Fixed instructions, task and output contract must fit the target budget (850,000 tokens by default).
- Workers send non-streaming OpenAI requests back to the router with `over1m-bg` and the no-rescue header. Yellow pool pressure caps fanout at two. Red pressure blocks new rescue at the router. A downstream 429 can terminate the batch.
- The server accepts `/v1/chat/completions` and `/v1/messages` with a fixed content length up to 256 MiB. It validates the final output before committing success. Streaming clients receive serialized SSE after completion. Allow for the entire processing deadline before the first byte.
- The calculation worker implements a restricted AST interpreter in a subprocess with resource limits. Use a dedicated unprivileged account and the supplied service controls. The process records timing and error categories without logging prompts.

See the [architecture guide](../../docs/OVER1M_AND_UNIFIED_MOA.md) for the separate unified framework and [load balancer reference](../../docs/LOAD_BALANCER.md) for admission, isolation and fallback behavior.
