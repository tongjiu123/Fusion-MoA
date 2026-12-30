# Over-1M rescue and the unified context RFC

“1M” means 1,048,576 tokens in the supplied examples. A model still has its native context limit. A virtual request can exceed it because the service reads parts of the input and fits selected evidence into a bounded final call. This can miss evidence. It does not expand the model's attention window.

## Choose the integration point

| | [Router and HTTP sidecar](../cluster/over1m_sidecar/README.md) | [Unified v0.10.2](../versions/v0.10.2-unified/README.md) |
| --- | --- | --- |
| Entry | Existing OpenAI and Anthropic routes, rescue on an eligible context overflow | An embedding application calls `UnifiedContextOrchestrator.handle()` |
| Admission | Router file switch, pool pressure and local reservations | Deployment, tenant and request policy plus pool state supplied by the caller |
| Execution | Loopback service, background subcalls through the router | In-process orchestration, configurable role endpoints or injected functions |
| Response | Buffered JSON or a completed result encoded as SSE | Buffered `UnifiedResponse` with status, body, headers and telemetry |
| Enablement | Start the service and enable the router switch | Import the library and bind roles in the application |

The two paths reuse the same [planner](../cluster/over1m_sidecar/strategy_router.py), virtual index, extraction tools and response validation. Starting the sidecar does not install the unified policy into the router. Choose one owner for overflow admission per request. Keep advisory models read-only and reserve final delivery for one writer.

## HTTP rescue and foreground isolation

```text
OpenAI chat / Anthropic messages
    -> router -> normal pool when the request fits
              -> eligible overflow -> switch and pool check
                   -> loopback sidecar -> prepass and bounded reads
                        -> loopback router, one reservation per subcall
                             -> scavenger or idle heavy peer
                   <- validated completion or rejection
```

The [router](../cluster/router/backup_router.py) reads `OVER1M-RESCUE` two directories above its containing directory. In this checkout that is the repository root. Only `auto`, `rlm` and `mapreduce` enable this path. Use `off` to close it. A missing or unreadable switch also closes it. Automatic planning may select hybrid internally. Client directives for the unified library do not control this switch.

1. **Separate the service.** The [systemd template](../cluster/ops/systemd/fusion-over1m-sidecar.service.template) limits CPU and memory and lowers scheduling priority. Keep the sidecar on `127.0.0.1:18049`. It accepts trusted internal headers without authenticating the original client. Restrict the upstream credential to the loopback router. See the [deployment guide](DEPLOYMENT.md) for startup and rollback.
2. **Check the pool.** Any queue, active load above 35%, heavy peer KV use of at least 70%, or insufficient load visibility can turn the pool red and close admission. Above 15% active load or at least 50% heavy KV use, yellow allows two concurrent rescues per router process and caps worker fanout at two. Green allows four rescues per process. These counters are local to each process.
3. **Mark every subcall.** The sidecar sends OpenAI chat requests with `X-Fusion-Traffic-Class: over1m-bg`, `X-Fusion-Over1M-No-Rescue: 1` and a tier. The router rechecks pressure and accepts background reservations only from loopback. It bypasses provider fallback, prefix affinity and fast peers. Strip internal control headers from untrusted traffic before forwarding it, especially behind a loopback reverse proxy.
4. **Reserve once.** Try the scavenger under its stricter thresholds first. In green, a drained or occupied heavy peer is ineligible. Available heavy peers need zero active and queued requests and KV below 40% when known. The last option is the scavenger under its yellow limits. No capacity yields a background 429. A failed rescue before commitment falls back to the original context error. See [load balancing](LOAD_BALANCER.md) for the selection algorithm.

This protects foreground routing decisions. Shared memory bandwidth, compute and caches can still affect latency. Compare foreground latency, queue depth and KV pressure with rescue off and on under a controlled synthetic load before raising limits.

## Universal planning

The [prepass](../cluster/over1m_sidecar/universal_prepass.py) normalizes supported media, checks inline image encodings and signatures, and can compact duplicate blocks. The planner keeps repeated occurrences for exact counting and restores them before indexing. It reserves space for the task, fixed instructions, tools and response format. A request whose fixed portion exceeds the target cannot be rescued by sharding.

| Strategy | Work performed | Limitation |
| --- | --- | --- |
| `universal-prepass-native` | In auto mode the normalized request already fits. Send one final call. | The admission path remains virtual even when no shards are needed. |
| `universal-mapreduce` | Read bounded shards, collect digests in source order and reduce oversized evidence. | Summaries are lossy. Partial extractions carry a truncation marker. |
| `universal-rlm` | Explore the [virtual context](../cluster/over1m_sidecar/virtual_context.py) by outline, search, slice, sub-reader or bounded calculation. | A targeted search cannot demonstrate exhaustive coverage. |
| `universal-hybrid` | Start with a broad Map pass and use its findings to guide targeted exploration. | Both stages consume the same request deadline. |
| `universal-rlm-fallback-mr` | Auto mode can retry a stalled exploration with Map in green, with at least 90 seconds left and at most 1,650,000 estimated segment tokens. | Unified also requires tenant permission for Map. Previous calls still count toward usage. |

For calculations, the [sandbox](../cluster/over1m_sidecar/sandbox.py) interprets an allowlisted subset of Python syntax over a bounded snapshot in a child process. The surrounding service still needs process and resource isolation. The [validator](../cluster/over1m_sidecar/validation.py) supports a subset of schema and tool contracts. Test the actual client schema, including tool choice and stop behavior. SSE is serialized after validation, so the caller may wait for the entire result before receiving the first event.

## Unified RFC · three-level fail-closed admission

The embedding application authenticates callers, chooses the tenant, counts the rendered prompt including tool and protocol overhead, and supplies a trustworthy pool tier. A missing tier defaults to green. If monitoring is unavailable, pass red explicitly. Never accept token counts, pool state or tenant limits directly from request metadata.

[Admission policy](../versions/v0.10.2-unified/fusion_unified/overflow_policy.py) checks the native boundary first. At or below `native_context_limit`, no switch file is read and no virtual index is built. The writer still needs room for the requested completion. An overflow request proceeds through these checks in order.

| Gate | Rule | Rejection label |
| --- | --- | --- |
| Deployment | `enabled` defaults to false. An optional switch file overrides the default mode. A configured missing, invalid or unreadable file closes admission. Relative paths resolve beside the config. | `overflow_disabled` |
| Tenant | Select a trusted `TenantOverflowPolicy`. Set `allow_overflow=False` for denied tenants. | `overflow_forbidden_for_tenant` |
| Request | An explicit opt-out wins. Set tenant `default_opt_in=False` to require an affirmative request. | `overflow_opted_out` or `overflow_opt_in_required` |
| Size | Use the smaller virtual ceiling, by default 16,000,000 deployment tokens and 8,000,000 tenant tokens. | `overflow_exceeds_virtual_limit` |
| Pressure | Unknown tiers and, by default, red shed immediately. Check the greater of local and supplied active counts against the tier cap. | `overflow_pool_busy_shed` or `overflow_busy` |
| Mode | The effective mode must be in the tenant allowlist. A request cannot reopen a higher gate. | `overflow_forbidden_for_tenant` |

`X-Fusion-Overflow-Context` accepts `off`, `auto`, `mapreduce`, `rlm` or `hybrid`. Invalid mode strings resolve to off. `X-Fusion-Overflow-Deadline` accepts positive finite seconds and can shorten the deployment and tenant limits. The application can separately supply an absolute monotonic deadline. Matching headers override these body fields for both protocols.

```json
{
  "metadata": {
    "fusion": {
      "overflow_context": true,
      "overflow_mode": "auto",
      "overflow_deadline_seconds": 120,
      "moa_advisors": false
    }
  }
}
```

The orchestrator consumes `metadata.fusion` from a copy. It returns admission failures with status 400 and a fixed reason label. OpenAI uses `context_length_exceeded` and Anthropic uses an `invalid_request_error` envelope. The policy never calls an endpoint to decide admission.

### Exercise the policy offline

Run from `versions/v0.10.2-unified/`. The count is synthetic. No HTTP client or endpoint is needed.

```python
from fusion_unified.overflow_policy import (
    DeploymentOverflowConfig, TenantOverflowPolicy,
    parse_request_directive, resolve_overflow_policy,
)

deploy = DeploymentOverflowConfig(enabled=True)
tenant = TenantOverflowPolicy(default_opt_in=False)
request = parse_request_directive({"X-Fusion-Overflow-Context": "auto"}, {})
over = deploy.native_context_limit + 1
assert resolve_overflow_policy(over - 1, deploy, tenant, request).mode == "off"
yellow = resolve_overflow_policy(over, deploy, tenant, request, "yellow")
assert yellow.admitted and yellow.effective_max_fanout == 2
assert not yellow.allow_moa_advisors
red = resolve_overflow_policy(over, deploy, tenant, request, "red")
assert red.reject_code == "overflow_pool_busy_shed"
```

## Evidence and role views

[Evidence ledger v3](../versions/v0.10.2-unified/fusion_unified/unified_ledger.py) records `evidence_ledger.v3` with one of two origins. Its lifetime is one request.

- `native_history` reuses deterministic [history parsing](../versions/v0.10.2-unified/collective_context/ledger.py). User requirements and tool exchanges point to observed messages. Shell action labels are lexical hints. A consultation can append a single memo when it fits, keeping the writer's original prefix intact.
- `virtual_context` distinguishes generated shard digests, verbatim source slices and calculation results. For example, `slice:10..24` refers to characters 10 through 23 in the indexed text. Spans carry line numbers and a source digest. A partial read uses its actual end. A supplied slice that differs from source text is rejected. Compute records have sequence IDs such as `calc:0`.

Coverage tracks omitted spans, unresolved slices, invalid images and partial shards. [Role views](../versions/v0.10.2-unified/fusion_unified/unified_views.py) use `static_shards.v3` and `expert_context_view.v3`. The planner sees a workspace outline, the critic sees cross-shard claims, and the auditor sees requirements, calculations and coverage. The builder measures the serialized JSON packet against the role's budget and marks clipping. Character caps are approximations. Use model-appropriate token budgets and verify prompt fit separately.

## CapabilityRoleRegistry

[The registry](../versions/v0.10.2-unified/fusion_unified/role_registry.py) requires a `primary_writer`. It orders endpoints by ascending priority and filters for context, maximum output, deadline, tier and availability before dispatch. A configured probe reads vLLM metrics or Gateway health. Its default cache lifetime is two seconds. Unknown probe results fail closed. An `idle_only` endpoint needs a working probe and a local reservation held until transport returns. Each invocation sends at most one request after selection. Optional roles can abstain or be skipped.

| Example | Use |
| --- | --- |
| [Single model](../versions/v0.10.2-unified/configs/single_model_overflow_off.json) | Start with the native writer and all hooks off. |
| [Heterogeneous](../versions/v0.10.2-unified/configs/generic_heterogeneous.json) | Bind a long reader and smaller reviewers. Overflow remains off until configured. |
| [C550 mapping](../versions/v0.10.2-unified/configs/metax_c550_mapping.json) | Keep the writer out of reader fallback and use a separately probed reader, idle heavy capacity and a file switch. |

Replace all example endpoints and models in a private config. Reference credentials via `api_key_env` or `api_key_file`. Required reader and synthesizer calls can fall back to the writer. To protect the foreground pool, set `allow_reader_fallback: false` on writer endpoints and account separately for synthesizer fallback. Use physically separate pools when strict resource separation is required.

**Traffic labels differ.** The library uses `foreground` or `background` and sends `X-Fusion-Over1M-No-Rescue: 1`. The HTTP router reserves the background lane only for loopback OpenAI chat with `over1m-bg`. A generic `background` header alone will not activate that lane. Bind roles directly to appropriate endpoints or use a trusted transport that maps the labels and propagates the effective tier for eligible subcalls.

## UnifiedMoACoordinator and final delivery

The [coordinator](../versions/v0.10.2-unified/fusion_unified/coordinator.py) is created for each request. All four hooks default to false in code. The examples can enable them individually.

| Hook | Effect |
| --- | --- |
| `enable_map_readers` | Read shards in parallel within the fanout limit. With the hook off, Map extraction runs serially. |
| `enable_planner_unstick` | Request a different next step on a native soft stall or an unproductive exploration turn. Consume each stall key once. |
| `enable_conflict_arbitration` | Re-read a bounded source span. Promote only an identical verbatim quote returned by both critic and auditor and found in the source. |
| `enable_funnel_panel` | Ask the critic and auditor for bounded advisory memos. Findings need valid references or an abstention. |

Green permits optional overflow advisors when policy allows. Yellow suppresses them and limits parallelism. The native path uses `primary_writer`. The virtual path uses `synthesizer`. Only a validated final reply returns 200. Clients execute any returned tool calls. A supported quote proves the text occurs in the source, without establishing whether the underlying claim is true.

Successful responses expose fixed labels through `X-Fusion-Context-Path`, `X-Fusion-Pool-Tier`, and, where applicable, `X-Fusion-Overflow-Strategy` and `X-Fusion-MoA-Roles`. Telemetry totals reported usage and elapsed call time by role, including completed reviews later discarded. Parallel call times can add up to more than wall time. Missing usage and work continuing after a timeout cannot be recovered from these totals. Keep raw packets, generated memos and source text out of operational logs.

For an injected writer example and the full offline test command, see the [unified quickstart](../versions/v0.10.2-unified/README.md). The synthetic tests check control flow, references, load shedding and protocol handling. Measure retrieval quality, cache hit rate, throughput and tail latency on your own deployment.
