# Entrance routing and failure boundaries

[Implementation](../cluster/router/backup_router.py) · [Configuration](../cluster/router/backup_router.template.json) · [Deployment](DEPLOYMENT.md)

A peer is a Gateway plus its executor, with a separate route through the
Claude Bridge. The router knows which peer it reserved. The engine owns its
actual KV cache. Affinity is a hint about where to find reusable work, never
proof that a prefix is still resident.

## Primary selection and translation

1. Authenticate against `api_keys` and normalize the path and model name.
   Direct aliases win. Lookup also supports provider prefixes, model tails,
   common separators, date variants and suffixes such as `-high`. A miss
   returns 404. The Fusion model and its short aliases go directly to Fusion.
2. For a configured primary, use `base_url` for OpenAI or
   `anthropic_base_url` for Messages. The caller body goes through unchanged,
   including its model name. An incompatible alias may therefore yield a
   vendor error. Set `api_key_env` to a dedicated secret variable. If the
   named variable is missing, Fusion takes over. **Omitting the field forwards
   caller credentials to the primary.** Keep `primary: {}` for local service.
3. Connection failures and HTTP 408, 429, 500, 502, 503, 504 and 529 can
   switch to Fusion before forwarding primary headers. Other primary responses
   are relayed. There is no retry after a primary stream starts.
4. On the Fusion path translate into the configured Gateway model. Responses
   can carry the requested model name and `metadata.served_as` can influence
   self-identification. Neither establishes the origin of the weights.
   Use the router log and `X-Fusion-Backup` response header to distinguish
   `primary` from `fusion-moa`. Disclose fallback to clients.

| Family in the example | Selected adaptations on the Fusion path |
| --- | --- |
| `kimi-k3.1-pro`, `kimi-k3`, `kimi-k3.2-flash` | Moonshot/Kimi aliases, effort suffixes, Kimi repetition default, partial assistant continuation |
| `glm-5.3` | Greedy decoding for OpenAI `do_sample=false`, translate thinking budget |
| `deepseek-flash` | Translate thinking and preserve trailing assistant prefix continuation |
| `qwen4-35b-a3b` | Preserve valid served name, translate effort and template controls |
| `minimax-m4` | MiniMax and OpenRouter-style names, reasoning options and message normalization |

The OpenAI adapter strips vendor-only keys. It uses assistant
`reasoning_details` text or summaries when `reasoning_content` is absent.
`max_completion_tokens` overrides `max_tokens`. A trailing partial/prefix
selects continuation. Later system turns normally become user turns for
template compatibility. The Messages adapter drops assistant
`redacted_thinking` blocks, retaining an empty text placeholder if necessary.
The live thinking policy and small-budget guard can further limit reasoning.
If callers leave collaboration implicit, queueing, active load, heavy
reservations or request size can suppress optional MoA. Watch
`congestion_moa_skip` before diagnosing a missing panel.

## Measuring and reserving load

`load_url` should point to Gateway `/health`. It exposes active **plus queued**
requests. The alternative vLLM running + waiting gauges miss jobs held above
the engine. Cold peers are probed concurrently. A single refresh per peer
uses a 1 s timeout, a 2 s cache and a background refresh window of 10 s
by default. Unreadable peers sort after measured ones. Ties rotate. If all
loads are unknown, rotation covers the pool. Drained peers are excluded
unless **all** peers are drained, when foreground dispatch reopens the full
list. To stop all traffic, close ingress.

A snapshot alone creates a sawtooth under bursts. A zero reading attracts
more work until the next poll, then the overloaded peer loses all new work.
`Peer._blend()` accounts for reservations between samples. Let `L` be the
remote depth, `S` the smaller of the local in-flight counts immediately before
and after that sample, and `I` the current local count.

```text
matched sample    raw = max(0, L - S) + I
other reading     raw = max(L, I)
unknown reading   raw and weighted are unknown
weighted          raw + sum(in-flight extra weights)
```

For example, `L=6, S=4, I=9` gives 11 jobs. When five local jobs finish
without a new poll the estimate falls to six. Scoring and the first
reservation share a dispatch lock. Network probes run outside it. Each
attempt releases its reservation, including on disconnect. Counters are
process-local and start cold on reload.

## Lane and KV scoring

Lower scores win before sticky overrides. `peer_raw_loads` records depths
and `peer_loads` records weighted loads **before** score adjustments.

| Default | Effect |
| --- | --- |
| Request above 256 KiB | Add bytes / 512 KiB to in-flight weight, capped at 16 |
| At least 400 KiB or four images | Classify as giant. Add 5 to fast peers while a heavy peer is present |
| Ordinary request | Add 32 for an in-flight giant, otherwise 2 on heavy peers, reduced to 0.5 for idle Messages aliases |
| Outside an active template cohort | Add 4 |
| KV usage above 0.70 | Add `min(12, 12 × (usage − 0.70) / 0.30)` |

`fusion.heavy_lane_peers` explicitly selects both b peers. An environment
override `ROUTER_HEAVY_LANE_PEERS` takes precedence. Foreground lanes permit
spillover. The KV poller samples `metrics_url` in parallel every 2 s with a
0.8 s timeout. Check `vllm:kv_cache_usage_perc` as a fraction. A failed
scrape leaves the last success usable for 15 s. Unknown pressure adds no
penalty. Compare `kv_poller_peers` on `/health` with the expected count.

## Three scopes of prefix affinity

* **Opening conversation.** Hash up to 64 KiB of canonical leading
  system/developer content and the first dialogue message. Fall back to
  the raw body head. A clean first delivery also leaves a single-use seed.
* **Rollout.** Mix the opening digest with a separately bounded digest of
  the first assistant turn including tool/function calls. A new branch may
  claim the seed once, then learns its own serving peer. This separates
  parallel continuations even after a long common prompt.
* **Template.** In the absence of stickiness, hash tools and the leading
  instructions (at least 512 bytes, system heads up to 1,024 characters).
  A deterministic cohort favors up to three fast peers or two heavy peers
  for giants. If the eligible subset already fits, no cohort bias applies.
  This is common in the four-peer example.

The two bounded tables each hold up to 16,384 entries with a one-hour
lifetime. Only clean generation deliveries publish affinity. Token counting
does not seed the next generation. Sticky selection uses **raw** depth for
queue and capacity checks. It loses preference if the lead over the minimum
exceeds 5, or 6 for requests of at least 128 KiB. Within two slots of active
capacity a shallower peer with headroom can be promoted directly.

A KV reading of at least 0.85 releases a sticky override if a readable
alternative has unknown KV, is below 0.85, or is at least 0.05 lower.
A weighted lead of at least 24 at raw depth ≥2 also releases it, comparing
same-lane peers first. Releasing a preference returns control to scores.
The original peer can still win.

## Messages, failover and streaming

The [Bridge YAML](../cluster/gateway/adapters/claude_bridge/litellm.template.yaml)
uses a unique `fusion-peer-*` alias per Gateway. Messages retries deduplicate
by **(bridge base, alias)**, OpenAI by Gateway base. Without a peer alias,
a shared default collapses those routes. A bridge failure can promote an
untried alternate host. Four aliases on one host still share its failure domain.

For `/v1/messages/count_tokens` on supported Fusion models, the router can
render text, thinking, tools and supported tool results locally using the
pinned tokenizer, adjacent `chat_template.jinja` and the sidecar counting
helper. Images, custom templates, missing dependencies and unsupported shapes
defer to the Bridge. A configured vendor primary still gets first refusal.

Connection failures and HTTP 429/502/503/504 can hand off to another target.
Selected 500 and bridge errors share the pre-commit stream retry limit
(`ROUTER_STREAM_HANDOFF_MAX_RETRIES=2`). On the last target a connection
failure or 502/503 can enter a bounded maintenance wait (2 s polls, 600 s
budget). A caller disconnect cancels the active upstream.

A Gateway can send HTTP 200 before the engine sees the body. The router
buffers the initial SSE headers and keep-alives, ignores initial Messages
pings and inspects the first data event. A retryable error or early EOF may
still be handed off. OpenAI has a timed hold limit. Once committed, the
router cannot switch peers or retract bytes. Check the stream terminator,
visible content or tool calls and `stream_handoffs`. Most API failures
are surfaced as 400 for compatibility. Check the internal `status` and
`note`, especially for timeouts and 499 disconnects. Exceptions include
health 503, model 404, empty uncommitted Messages streams 502 and background
shedding 429.

## Overflow isolation

Only eligible overflows can enter rescue. The ordinary generation path
does not call the sidecar for every request. The local preflight defaults
to a 1,500,000-character gate and requires a lower bound above 1,048,576
tokens plus 4,096. Recognized backend input overflow can bypass that
margin. A prompt that fits but requests too much output is a different case.

The pool ratio is the sum of the larger of measured active and local
in-flight per usable peer divided by summed active capacity (fallback 24
per peer). Use the maximum live heavy-lane KV fraction. Evaluate red first.

| Tier | Trigger | Router rescue slots per process | Background eligibility |
| --- | --- | ---: | --- |
| Red | No usable load readings, any observed queue, ratio >0.35 or heavy KV ≥0.70 | 0 | Shed |
| Yellow | Ratio >0.15 or heavy KV ≥0.50 | 2 | D16 only |
| Green | Otherwise | 4 | D16 first, then idle heavy peers, then relaxed D16 check |

The loopback sidecar sends `X-Fusion-Traffic-Class: over1m-bg` and a
no-rescue header on OpenAI subcalls. The router rechecks the pool and
honors a stricter yellow request. `reserve_over1m_bg` bypasses primary
vendors, sticky state, fast lanes, MoA, retries and maintenance waits.
D16 must report running and waiting gauges with zero waiting. Strict
limits are running <2 and KV <0.60, relaxed limits <4 and KV <0.70 when
KV is reported. The green heavy alternative requires zero active and
queued jobs, an atomic idle reservation and KV absent or <0.40. These
checks bound competition, but do not preempt work already running.

For a drill use [the deployment checklist](DEPLOYMENT.md) and the
[offline router tests](../cluster/router/tests/). Compare queue depth,
cache hits and first-token latency for ordinary traffic with rescue off
and on. A healthy router alone cannot establish an isolation guarantee.
