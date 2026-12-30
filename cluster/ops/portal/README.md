# Optional private chat portal

The portal serves a Chinese chat UI, streams OpenAI and Anthropic responses,
and exposes backend status and allowlisted Gateway trace fields for a task.
It requires Python 3.10 and the standard library. It binds to `127.0.0.1:19080`
by default. Keep it behind a trusted, authenticated TLS proxy. The UI and
`/health` are public to anyone with network access to the portal.

From the deployment root, provision `.portal-api-keys` privately with mode
0600. Each line contains a key or a `name:key` pair. The browser keeps its key
in page memory. Client credentials do not pass through to upstream services.

```bash
export FUSION_DEPLOY_DIR=/opt/fusion-moa
python3 cluster/ops/portal/fusion_portal.py \
  --api-keys "$FUSION_DEPLOY_DIR/.portal-api-keys" \
  --gateway http://127.0.0.1:19036 --bridge http://127.0.0.1:19037
```

Open `http://127.0.0.1:19080/` and enter the portal key in **设置**. With the
default direct Gateway and Bridge targets, routing bypasses the entrance and
its drain policy. Isolate this traffic before maintenance. For pooled traffic,
set both upstream origins to the router before launching without the two
explicit URL flags.

```bash
export FUSION_PORTAL_GATEWAY=http://127.0.0.1:18043
export FUSION_PORTAL_BRIDGE="$FUSION_PORTAL_GATEWAY"
export FUSION_PORTAL_UPSTREAM_KEY_FILE="$FUSION_DEPLOY_DIR/.shim-upstream-key"
python3 cluster/ops/portal/fusion_portal.py --api-keys "$FUSION_DEPLOY_DIR/.portal-api-keys"
```

The upstream file holds one **router** credential and is used for both
protocols. Keep it separate from the engine credential in `.api-key`. Supply origins without `/v1`. For the service template set
`FUSION_PORTAL=1` and any upstream overrides in the watchdog environment.
Never run two listeners for the same port.

- `FUSION_PORTAL_HOST` and `FUSION_PORTAL_PORT` set the bind address and port.
  Non-loopback binds require an API key file.
- `FUSION_PORTAL_BACKENDS` or `--backends` takes comma-separated entries
  such as `D12=http://127.0.0.1:19390,D16=http://127.0.0.1:19392`. Probes
  use unauthenticated `/v1/models`. Protected engines can appear unavailable.
- `FUSION_PORTAL_TRACE` or `--trace` points to one Gateway trace file.
  Trace lookup covers only that file. A routed request can land on another
  Gateway. Task IDs do not provide tenant isolation. Restrict this diagnostic
  surface to trusted operators.
- `/portal/records` is disabled unless `--records` explicitly names an
  operator-provided JSON object. The whole object becomes readable to portal
  users. No records or case bundles ship with this template.

See the [deployment guide](../../../docs/DEPLOYMENT.md) for router configuration.
