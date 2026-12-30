# Serving cluster

The example runs one entrance, one Claude Bridge and four Gateway processes
on a control host. Two executor engines are local and two are reached over
a protected backend network. Each Gateway has its own loopback reasoning shim.
The three reviewers are shared. The control host can run without accelerators
if all engine traffic is forwarded securely.

| Component | Example ports | What to configure |
| --- | --- | --- |
| [Router](router/backup_router.py) | 18043 | [Peer and model template](router/backup_router.template.json), caller keys, optional provider credentials |
| [Claude Bridge](gateway/adapters/claude_bridge/) | 19037 | [One model alias per Gateway](gateway/adapters/claude_bridge/litellm.template.yaml) |
| [Gateways](gateway/run_gateway.sh) | 19036, 19126, 19046, 19056 | [Model IDs, upstream URLs, admission and media](gateway/config/gateway.template.json) |
| [Local](router/d12_reasoning_shim_local.py) and [remote](router/d12_reasoning_shim_remote.py) shims | 19391, 19401, 19411, 19421 | Listen port, target port and optional remote host |
| D12 engines | 19390, 19400 on each node | OpenAI-compatible servers, optional [C550 patches](engine_patches/README.md) |
| D16, D9, D13 | 19392, 19393, 19394 | Shared reviewers, D16 may also accept idle background work |
| [Sidecar](over1m_sidecar/README.md) | 18049 | Loopback, disabled at ingress until opted in |
| [Prober](router/remote_engine_prober.py) and [operations](ops/ops.sh) | No listener | Match engine metrics endpoints and drain paths |
| [Dashboard](ops/dashboard/README.md), [portal](ops/portal/README.md) | 18099, 19080 | Optional private UIs |

## Quickstart

Run from the repository root with Python 3.10. The tests use local fixtures.
The Bridge runtime and GPU stack are separate deployments.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r cluster/gateway/requirements.txt -r cluster/over1m_sidecar/requirements.txt
python3 -B -m unittest discover -s cluster/router/tests -v
python3 -B -m unittest discover -s cluster/over1m_sidecar/tests -v
PYTHONPATH=cluster/gateway python3 -B -m unittest discover -s cluster/gateway/v0948_next/tests -v
```

For one executor, point the first shim at your local engine, run the first
Gateway with `--mode d12-only`, and keep just `node1-a` in the private router
configuration. Set `heavy_lane_peers` to an empty list, remove
`over1m_scavenger` and keep rescue off. Retain the general and first peer
aliases in the Bridge. The router health check tests both protocols.

Follow the [English guide](../docs/DEPLOYMENT.md) or
[中文手册](../docs/DEPLOYMENT.zh-CN.md) for setup and smoke tests. See the
[load balancer](../docs/LOAD_BALANCER.md) for failure handling and the
[overflow design](../docs/OVER1M_AND_UNIFIED_MOA.md) for the distinction
between the HTTP sidecar and the separately invoked unified library.
