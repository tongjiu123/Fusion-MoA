# Deploy and operate the serving cluster

[简体中文](DEPLOYMENT.zh-CN.md) · [Component map](../cluster/README.md) · [Routing decisions](LOAD_BALANCER.md)

This example uses a Linux control host, four D12 executors across two nodes
and three shared reviewers. Start with rescue disabled. Use synthetic traffic
until both protocols and all four peer assignments have been checked.

```text
OpenAI /v1/chat/completions         Anthropic /v1/messages (+ /count_tokens)
             \                       /
              backup_router.py :18043  ----> optional protocol primary
                 |         \                 failure before commit -> Fusion
                 |          Claude Bridge :19037 (one alias per peer)
                 +----------+-----------------------+
                            v                       |
               Gateway x4 ---> shared D16 / D9 / D13 reviewers
                    |                               |
               Reasoning Shim x4 -> D12 engines x4  |
                                                    |
 eligible overflow -> sidecar :18049 -> router (over1m-bg)
                                      -> D16 or idle heavy D12
 prober -> engine health + metrics -> drain flags
 dashboard <- health + logs              portal -> chat endpoints
```

The router makes the placement decision for both protocols. The Bridge
translates Messages to the selected Gateway. D12 produces the only final
answer or native tool calls. Reviewers provide advice, and the caller
executes tools. The [unified library](OVER1M_AND_UNIFIED_MOA.md) has a
separate application integration point.

## Prepare a private deployment

Use a fresh checkout at `/opt/fusion-moa` owned by an unprivileged `fusion`
account. Run the Bash examples as that account in the same shell. Use an
administrator for the indicated system installation steps. If relocating,
change absolute paths in the JSON, units, environment files and logrotate
rules together. Install Python 3.10 with venv and pip, curl, Bash 4+, GNU
coreutils, procps, util-linux, iproute2, systemd and logrotate. Node.js is
needed for the dashboard. Separate the Bridge dependencies from the
Gateway. Size GPU and host memory against the actual checkpoint, maximum
context and concurrency. Weights, accelerator drivers and engines are
operator supplied.

```bash
cd /opt/fusion-moa
umask 077
export FUSION_DEPLOY_DIR="$PWD" D="$PWD"
export FUSION_ROUTER_CONFIG="$D/backup_router.json"
python3 -m venv .venv
python3 -m venv .venv-bridge
. .venv/bin/activate
export FUSION_PYTHON="$D/.venv/bin/python3"
python3 -m pip install -r cluster/gateway/requirements.txt -r cluster/over1m_sidecar/requirements.txt
.venv-bridge/bin/python3 -m pip install -r cluster/gateway/adapters/claude_bridge/requirements.txt
mkdir -p runs
```

Only expose the router through a TLS and authentication boundary with
rate and body limits. Disable proxy buffering for SSE, allow long upstream
timeouts and strip client-supplied `X-Fusion-Traffic-Class` and
`X-Fusion-Over1M-*` headers. A local proxy looks like loopback to the router.
Restrict backend HTTP to a protected network or authenticated tunnels.
Restrict outbound image fetches and keep management interfaces private.
`198.51.100.12` is a documentation address. Export `NODE2` with the actual
second host and replace the address in both metrics URLs. For tunnels,
update shim target ports and metrics URLs together.

| Peer | Gateway | Shim | D12 | Lane | Bridge alias |
| --- | ---: | ---: | --- | --- | --- |
| node1-a | 19036 | 19391 | 127.0.0.1:19390 | Fast | fusion-peer-node1-a |
| node1-b | 19126 | 19401 | 127.0.0.1:19400 | Heavy | fusion-peer-node1-b |
| node2-a | 19046 | 19411 | 198.51.100.12:19390 | Fast | fusion-peer-node2-a |
| node2-b | 19056 | 19421 | 198.51.100.12:19400 | Heavy | fusion-peer-node2-b |

| Service | Port | Probe |
| --- | --- | --- |
| Router | 18043 | `/health`, `/v1/models` |
| Claude Bridge | 19037 | `/health/liveliness` |
| D16 / D9 / D13 | 19392 / 19393 / 19394 | `/v1/models` |
| Over-1M | 18049 | `/health`, `/stats` |
| Dashboard / Portal | 18099 / 19080 | `/api/ping`, `/health` |

## 1. Bring up the engines

Start each model with its own OpenAI-compatible server, binding the ports
above. For example, on a compatible vLLM host with a local checkpoint,
run `vllm serve "$MODEL_DIR" --served-model-name "$MODEL_ID" --host 127.0.0.1 --port 19390`.
Select a distinct device group per replica, enable prefix caching and
validate a text request before adding media. Repeat with the appropriate
IDs and ports for the second replica and reviewers. Check the
[Gateway model settings](../cluster/gateway/config/gateway.template.json)
against each server's `/v1/models`. The reviewers in this layout expect
trusted local access. Use a local credential-injecting proxy if required.
The optional clamp retry uses `/tokenize`. The prober needs unauthenticated
internal `/health` and vLLM-compatible `/metrics`.

```bash
: "${NODE2:?Set NODE2 to the protected second engine host}"
for host in 127.0.0.1 "$NODE2"; do
  for port in 19390 19400; do
    curl -fsS --max-time 5 "http://$host:$port/health"
    curl -fsS --max-time 5 "http://$host:$port/metrics" |
      grep -E 'vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc)'
  done
done
for port in 19392 19393 19394; do
  curl -fsS "http://127.0.0.1:$port/v1/models"
done
```

For **MetaX C550 only**, follow the [FlagOS vLLM 0.32 guide](../cluster/engine_patches/README.md)
before launching. With the reviewed image, mounts and device layout in place,
run `bash cluster/engine_patches/launch_local_tp2.sh.template node1 all`
on the first engine host and use `node2 all` on the second. Launchers replace
same-name containers. Defaults bind to loopback, so arrange protected
forwarding or set a restricted `BIND_HOST` and provision `VLLM_API_KEY` on
the second node. Fast a avoids L2 offload, heavy b uses 160 GiB of native
host KV. Both use MTP-3 and graph capture up to 96. Test one slot before
rolling out. `HEAVY_KV_OFFLOAD_GB=0` disables L2 on relaunch.

## 2. Start the reasoning shims and set thinking policy

Run from the deployment root so the per-port request logs are discoverable.
Use the local variant for the first unkeyed engine. The remote variant also
works locally and accepts `LISTEN_PORT TARGET_PORT TARGET_HOST`. Provision
the **engine** key in `.api-key` with mode 0600 for the two remote commands.
Omit the key-file setting only on unkeyed protected endpoints. The shims
normalize `reasoning` to `reasoning_content` in JSON and SSE, handle the
thinking boundary and can retry an output-budget overflow once. Full-body
shim captures are disabled below. Metadata logs still need access controls.

```bash
export SHIM_CAPTURE_DIR=''
cp -n cluster/router/THINKING-POLICY.example "$D/THINKING-POLICY"
python3 -u cluster/router/d12_reasoning_shim_local.py 19391 19390 >>shim-19391.log 2>&1 &
python3 -u cluster/router/d12_reasoning_shim_remote.py 19401 19400 127.0.0.1 >>shim-19401.log 2>&1 &
for pair in '19411 19390' '19421 19400'; do
  read -r shim engine <<< "$pair"
  SHIM_UPSTREAM_KEY_FILE="$D/.api-key" python3 -u cluster/router/d12_reasoning_shim_remote.py \
    "$shim" "$engine" "$NODE2" >>"shim-$shim.log" 2>&1 &
done
```

The **router** reads `THINKING-POLICY` per generation and health check.
Choose `passthrough`, `cap-medium`, `cap-low`, `default-off`,
`default-off-cap-low` or `force-off`. Missing or invalid text means
`passthrough`. Use this atomic helper for live switches and check
`thinking_policy` on the router's `/health`.

```bash
switch_mode() {
  local tmp
  tmp=$(mktemp "$D/.$1.XXXXXX") || return 1
  printf '%s\n' "$2" > "$tmp" && mv -f "$tmp" "$D/$1"
}
switch_mode THINKING-POLICY default-off-cap-low
```

## 3. Start the Gateway pool and Claude Bridge

Copy the environment template once. Its keys and values must be strings.
Process environment overrides file values.

```bash
cp -n cluster/gateway/config/gateway.template.json "$D/gateway.local.json"
```

Edit `gateway.local.json` for the served IDs and expert URLs. Keep
`proposal_review` and the 120 s review budget for full mode. Use
`--mode d12-only` for managed execution without auxiliary models.
Admission is per Gateway, 24 active and 32 queued, with a 900 s queue
timeout. Zero removes a limit. Set lower caps for smaller engines. The
media template enables up to 32 attachments. Install OpenCV in
`FUSION_MEDIA_PROBE_PYTHON` for video and supply ffmpeg for animated
images. Leave `FUSION_CAPTURE_DIR` empty for normal operation.

```bash
for pair in '19036 19391' '19126 19401' '19046 19411' '19056 19421'; do
  read -r gw shim <<< "$pair"
  FUSION_PORT="$gw" D12_BASE_URL="http://127.0.0.1:$shim/v1" \
    FUSION_RUN_ID="peer-$gw" FUSION_RUNS_DIR="$D/runs/$gw" \
    FUSION_MAINTENANCE_FILE="$D/MAINTENANCE-$gw" PYTHON="$FUSION_PYTHON" \
    bash cluster/gateway/run_gateway.sh --config "$D/gateway.local.json" --mode full \
    >>"gateway-$gw.log" 2>&1 &
done
```

Wait for each Gateway to be ready. Verify the [Bridge YAML](../cluster/gateway/adapters/claude_bridge/litellm.template.yaml)
against the table. Each peer's `anthropic_model` must match exactly one
`model_name` whose `api_base` equals that peer's `openai_base`. The general
alias points to the first Gateway. Using it for every peer concentrates
Messages there. For a modified layout set `LITELLM_CONFIG` to the absolute
path of a private `litellm.local.yaml`.

```bash
for gw in 19036 19126 19046 19056; do curl -fsS "http://127.0.0.1:$gw/health"; done
LITELLM_BIN="$D/.venv-bridge/bin/litellm" \
  bash cluster/gateway/adapters/claude_bridge/run_bridge.sh >>bridge-19037.log 2>&1 &
```

Check `bridge-19037.log` for callback import failures. A single Bridge
is a shared failure domain. The optional [TCP relay](../cluster/router/bridge_forward.py)
takes bind host, bind port, target host and target port. It adds no
authentication or encryption.

## 4. Configure load balancing and provider failover

Create a private working copy. Use your secret provisioner to populate
`api_keys` with a nonempty array of unique random caller keys. Empty
disables authentication. Never serve with the published placeholder.

```bash
cp -n cluster/router/backup_router.template.json "$FUSION_ROUTER_CONFIG"
chmod 600 "$FUSION_ROUTER_CONFIG"
```

Edit both node2 addresses and verify `drain_file` paths. Keep the b peers
in `heavy_lane_peers` and leave `capture_dir` null. The seven routes are
`kimi-k3.1-pro`, `kimi-k3`, `kimi-k3.2-flash`, `glm-5.3`, `deepseek-flash`,
`qwen4-35b-a3b` and `minimax-m4`. Each empty `primary` means local Fusion.
For an authorized provider, replace that model's `primary` with a block
like this, substituting real approved endpoints and omitting unsupported
protocols.

```json
{
  "base_url": "https://provider.example/v1",
  "anthropic_base_url": "https://provider.example/v1",
  "api_key_env": "PROVIDER_API_KEY",
  "timeout_seconds": 60
}
```

Inject the named variable through the service environment. Omitting
`api_key_env` allows caller credentials to reach the vendor. A configured
but absent variable triggers local fallback. The provider receives the
original body, including the requested alias. Disclose substitution and
data destinations. See [failover and SSE](LOAD_BALANCER.md) for status
codes and retry limits.

For local counting and overflow preflight, set
`export ROUTER_OVER1M_TOKENIZER_PATH="$D/tokenizer.json"` **before startup**
and provide the corresponding `chat_template.jinja` alongside it. The router
checks the vocabulary against `_OVER1M_DIGEST`. A mismatch disables the
local tokenizer path. Unsupported Messages counts defer to the Bridge.
For other models verify context limits and counting assumptions, or set
`ROUTER_FAST_REJECT_OVER_1M=0` to disable this model-specific overflow path.

```bash
curl -fsS http://127.0.0.1:19037/health/liveliness
python3 - <<'PY'
import os
from cluster.router.backup_router import Config
cfg = Config(os.environ["FUSION_ROUTER_CONFIG"])
if not cfg.api_keys or any(not k.strip() or k.startswith("REPLACE_") for k in cfg.api_keys):
    raise SystemExit("Provision private router keys before starting")
print(cfg.host, cfg.port, [p.name for p in cfg.fusion_peers], sorted(cfg.heavy_lane_peers))
PY
```

Continue only after the checks pass. Choose **one** lifecycle. For systemd
skip the next block and use step 6, placing persistent variables in a
protected `router.env`. For a foreground lab session with background jobs
in this shell, run the following commands.

```bash
python3 -u cluster/router/backup_router.py --config "$FUSION_ROUTER_CONFIG" >>backup-router.log 2>&1 &
python3 -u cluster/router/remote_engine_prober.py >>prober.log 2>&1 &
```

On Linux with `SO_REUSEPORT`, run `bash cluster/ops/ops.sh router-reload`
as the manual service owner with the same environment, or
`sudo systemctl reload fusion-supervise` for the supervised router. Keep the
listen address and port unchanged. A replacement binds first. The helper
checks both listeners and health, then signals the old process to drain
for up to 7,200 s. This avoids a planned listen gap on supported kernels.
Affinity and reservations are process-local. Verify long streams separately.
Without socket sharing, schedule a maintenance window.

## 5. Optional Over-1M service and four layers of foreground protection

Keep `OVER1M-RESCUE` absent or set to `off` until the router and all
upstreams are healthy. The switch lives **at the checkout root**, derived
from the router source location. It is independent of the config filename.
The [sidecar unit](../cluster/ops/systemd/fusion-over1m-sidecar.service.template)
selects universal processing, disables nested MoA and sets a 300 s
deadline and four-way fanout. Supply the same tokenizer files as above.
For the sidecar, `.shim-upstream-key` holds a **router** credential, distinct
from the engine key. Alternatively set
`OVER1M_UPSTREAM_API_KEY_FILE=/opt/fusion-moa/backup_router.json` in
`over1m.env` to use the first key. Use a regular non-symlink file owned by
`fusion` with mode 0600. Authenticated upstream is fixed to
`http://127.0.0.1:18043/v1`. Wait for readiness after unit startup.

```bash
sudo install -m 0644 cluster/ops/systemd/fusion-over1m-sidecar.service.template \
  /etc/systemd/system/fusion-over1m-sidecar.service
sudo systemctl daemon-reload
sudo systemctl enable --now fusion-over1m-sidecar.service
curl -fsS http://127.0.0.1:18049/health
curl -fsS http://127.0.0.1:18049/stats
```

1. **Resource limits.** A separate service uses `Nice=15`, `CPUQuota=200%`,
   `IOSchedulingClass=idle`, `OOMScoreAdjust=500` and `MemoryMax=8G`.
2. **Pool pressure.** Any observed queue, unusable load visibility, active
   ratio >35% or heavy KV ≥70% closes admission. Above 15% or at KV ≥50%,
   yellow permits two rescues per router process. Green permits four.
3. **Background tag.** Loopback `over1m-bg` calls cannot use fast lanes,
   vendor primaries, prefix affinity or recursive rescue. Admission is
   checked again on each call. No slot yields 429.
4. **D16 scavenger.** D16 needs spare capacity and no queue. Only green
   can also reserve an idle heavy lane. Align the scavenger's model with
   D16 and expose its metrics internally. Remove `over1m_scavenger` when
   no suitable endpoint exists. Yellow then sheds all background calls.

Enable only on an isolated canary after the checks in step 7.

```bash
switch_mode OVER1M-RESCUE auto
```

Valid enabled values are `auto`, `rlm` and `mapreduce`. The router checks
for an eligible overflow first. A failed rescue before commitment retains
the context error. Streaming is replayed after validation. These controls
protect the normal ≤1M path but cannot guarantee zero resource contention
or lossless answers. Measure both. See the [sidecar guide](../cluster/over1m_sidecar/README.md).

## 6. Supervision, rollout and observability

Install the watchdog only if you skipped the manual router/prober start.
It owns these two processes and optional UIs. Manage engines, shims,
Gateways and Bridge separately under your service manager using the same
working directories, commands and environment. The sidecar has its own
unit. `PAUSE-router` or `PAUSE-prober` in the deployment directory suppresses
restarts without stopping an existing process.

```bash
sudo install -m 0644 cluster/ops/systemd/fusion-supervise.service.template \
  /etc/systemd/system/fusion-supervise.service
sudo systemctl daemon-reload
sudo systemctl enable --now fusion-supervise.service
sudo systemctl status fusion-supervise.service --no-pager
```

The [prober](../cluster/router/remote_engine_prober.py) takes engine host
and port from each `metrics_url` at startup. For an explicit map use e.g.
`FUSION_PROBER_ENGINES_JSON='{"node1-a":["127.0.0.1",19390]}'` and set
`PROBER_HEAVY_PEERS` as needed. With no override or default config it
uses two local engines. Check the start event in `prober.log`. Health
probes run about every five seconds. Two failures drain, two successes
release only prober-owned flags. Stalled token progress with active jobs
also drains. Thresholds increase from 120 s to 240 s for light concurrency,
300 s for lightly loaded heavy peers and 450 s for a single job.

Before rolling a peer, verify another healthy peer is available.

```bash
bash cluster/ops/ops.sh status
bash cluster/ops/ops.sh drain node1-b
curl -fsS http://127.0.0.1:19126/health
```

Wait for `active_requests` and `queued_requests` to reach zero. Missing
health is unknown. Keep the flag in place, upgrade the selected engine,
shim or Gateway, then verify the engine, a direct Gateway completion
and Bridge alias before rejoining. Never manually clear an automatic
drain. Foreground routing uses the entire pool if every peer is drained.

```bash
bash cluster/ops/ops.sh undrain node1-b
bash cluster/ops/ops.sh status
```

After editing peer membership, reload the router and refresh the prober
map (restart the manual prober or use `bash cluster/ops/ops.sh prober-reload`
under the watchdog). Review `backup-router.log`, `prober.log`, Gateway
traces, shim logs and `journalctl -u fusion-over1m-sidecar`. Protect logs
like request data. Review [rotation templates](../cluster/ops/logrotate/)
on their respective hosts before installing them under `/etc/logrotate.d/`.
Set separate retention for traces, prober logs and shim metadata. Capture
pruning defaults to dry run. Archive anything required before using `--apply`.

```bash
sudo logrotate -d cluster/ops/logrotate/fusion-moa.template
bash cluster/ops/prune-captures.sh.template --dry-run
```

Optional [dashboard](../cluster/ops/dashboard/README.md) and
[portal](../cluster/ops/portal/README.md) use `FUSION_DASHBOARD=1` and
`FUSION_PORTAL=1` in the watchdog environment. Provision `.portal-api-keys`
separately. Default portal traffic targets a single Gateway and Bridge.
To exercise the pool set both `FUSION_PORTAL_GATEWAY` and
`FUSION_PORTAL_BRIDGE` to `http://127.0.0.1:18043` and supply
`FUSION_PORTAL_UPSTREAM_KEY_FILE` with a private router key. Keep both UIs
behind access controls.

## 7. Preflight checks and rollback

Run with shell tracing disabled and local routes only. The helper reads a
key silently and passes the header via standard input. Inspect the status
line **and** response body.

```bash
base=http://127.0.0.1:18043
curl -fsS "$base/health"
read -rsp 'Router key: ' key && printf '\n'
call_router() {
  printf 'Authorization: Bearer %s\n' "$key" |
    curl -sS -i --max-time 360 -H @- -H 'Content-Type: application/json' "$@"
}
call_router "$base/v1/models"
call_router "$base/v1/chat/completions" \
  -d '{"model":"fusion","messages":[{"role":"user","content":"Return the word ready."}],"max_tokens":64}'
call_router "$base/v1/messages" -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"kimi-k3.2-flash","messages":[{"role":"user","content":"Say hello."}],"max_tokens":64,"stream":true}'
call_router "$base/v1/messages/count_tokens" -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"minimax-m4","messages":[{"role":"user","content":"Count this."}]}'
unset key
```

- Expect both protocol probes up, the configured policy and four fresh
  KV readings when all peers export them. Check for a real answer, a
  complete Messages stream ending in `message_stop` and positive
  `input_tokens`. Look for `route=local_count_tokens` in structured logs
  to confirm the local path.
- Send several distinct simultaneous chats with different openings. Check
  `peer` across both protocols. Then append turns to a long stable prefix.
  Compare `affinity_scope`, peer, time to first token and engine
  `prefix_cache` counters before and after. A repeated peer alone proves
  no cache hit.
- On a disposable canary set one primary to an unused loopback port
  with a named test credential variable. Expect a connection failure and
  `X-Fusion-Backup: fusion-moa`. Remove the override. Test failed peers
  and early SSE errors with the offline suite. No duplicate output is
  allowed after commitment.
- Run the offline canary tests first. With rescue off, send a synthetic
  text prompt independently counted above the native input limit plus
  margin. Expect a context error. Enable `auto` under green load, repeat
  and inspect `X-Fusion-Over1M-Strategy`, `/stats` and background peers.
  Verify red shedding, compare ordinary traffic latency and queueing,
  then switch off. Avoid production captures and billable primary routes.

```bash
python3 -B -m unittest discover -s cluster/router/tests -p 'test_*.py' -v
python3 -B -m unittest discover -s cluster/over1m_sidecar/tests -p 'test_*.py' -v
PYTHONPATH=cluster/gateway python3 -B -m unittest discover -s cluster/gateway/v0948_next/tests -v
PYTHONPATH=versions/v0.10.2-unified python3 -B -m unittest discover -s versions/v0.10.2-unified/tests -v
```

### Rollback

For a same-port configuration change, save a known-good private copy
as `backup_router.json.bak` before editing. Protect the backup like the
original. For a supervised deployment define this helper once and run
`rollback_router` to close rescue and restore the saved configuration.

```bash
rollback_router() {
  switch_mode OVER1M-RESCUE off || return 1
  local tmp
  tmp=$(mktemp "$D/.rollback.XXXXXX") || return 1
  install -m 0600 "$D/backup_router.json.bak" "$tmp" &&
    mv -f "$tmp" "$FUSION_ROUTER_CONFIG" &&
    sudo systemctl reload fusion-supervise.service &&
    curl -fsS http://127.0.0.1:18043/health
}
```

For manual operation substitute the manual reload command. Refresh the
prober when membership changes. To revert code, restore the previous
release and its matching environments one drained peer at a time, then
restore the corresponding Bridge mappings and router. Re-run both
protocol checks. Switching rescue off stops new admissions. Wait for
active work to finish before stopping the optional sidecar.
