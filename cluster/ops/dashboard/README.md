# Local operations dashboard

Run on the router host with Node.js 18+ and Python 3.10. Both programs use only
their standard libraries. Keep the dashboard on loopback behind an authenticated
access layer. It has **no login** and shows internal addresses, queue depths,
drain flags, timing, model IDs and per-request metadata.

From the deployment root containing `cluster/` and a private router config, run

```bash
export FUSION_DEPLOY_DIR=/opt/fusion-moa
export FUSION_ROUTER_CONFIG="$FUSION_DEPLOY_DIR/backup_router.json"
export FUSION_PYTHON="$FUSION_DEPLOY_DIR/.venv/bin/python3"
node cluster/ops/dashboard/server.js
```

Open `http://127.0.0.1:18099/`. For a watchdog-managed instance, set
`FUSION_DASHBOARD=1` in the watchdog environment instead of starting another copy.
`FUSION_BIND` and `FUSION_PORT` control the listener. A reverse proxy should pass
`Host: 127.0.0.1` and restrict the API and UI to operators.

- `GET /api/ping` checks the Node process. `GET /api/live` probes the router,
  Gateways, Claude Bridge, engines and reviewers. The four-second cache avoids
  polling every endpoint once per browser. Local process checks use `pgrep` and
  `ss` on Linux. A missing measurement is unknown.
- The collector reads `fusion.peers` on each collection. It uses `openai_base`,
  `anthropic_base`, `metrics_url` and `drain_file` from the
  [router configuration](../../router/backup_router.template.json). Use trusted
  internal HTTP endpoints. Set optional peer fields `machine` and `shim_port` if
  names and ports differ from the [example topology](../../README.md). The local
  shim writes `d12-requests.jsonl`, other shims write `d12-requests-PORT.jsonl`.
  Use `shim_port: null` for a direct engine.
- Set `FUSION_DASH_EXPERTS_JSON` to an object mapping role names to HTTP origins.
  The defaults use loopback ports 19392–19394. Set it to `{}` to omit reviewers.
  `FUSION_DASH_ENGINE_KEY_FILE` is optional. Its credential goes to **all**
  configured engine model probes. The router key stays with the local router.
- `GET /api/q?from=2026-01-01T00:00:00Z&to=2026-01-01T01:00:00Z&bucket=5`
  reads local logs and optional capture files. The window is limited to 31 days,
  2,000 buckets, two simultaneous jobs by default (`FUSION_MAX_CONCURRENT_Q`)
  and four waiting jobs. There is no remote file transfer. Missing captures
  leave some prefill and token metrics unavailable. Keep capture disabled unless
  access, retention and consent have been reviewed.
- Override `FUSION_ROUTER_LOG` or `FUSION_DASH_CACHE` to relocate
  `$FUSION_DEPLOY_DIR/backup-router.log` or the local `.dashboard-cache`
  model metadata directory. Protect logs, cache and exported CSV files.

See the [deployment guide](../../../docs/DEPLOYMENT.md) for supervision and rotation.
