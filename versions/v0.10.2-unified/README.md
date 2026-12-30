# Fusion MoA v0.10.2 unified

This Python 3.10 library implements the [unified context RFC](../../docs/OVER1M_AND_UNIFIED_MOA.md) through the four collaboration hooks. Run it on Linux or macOS. The offline examples require only the standard library and a complete repository checkout. Run the commands from this directory.

## Offline quickstart

```sh
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
python3 -m unittest discover -s "$PWD/tests" -p "test_*.py"
```

The following example uses a local callable. It makes no model or probe requests.

```python
from fusion_unified.coordinator import UnifiedContextOrchestrator
from fusion_unified.role_registry import RoleCallResult

def offline(spec, payload, headers, timeout):
    return RoleCallResult("", spec.endpoint_id, "ok",
                          usage={"prompt_tokens": 12, "completion_tokens": 1})

app = UnifiedContextOrchestrator.from_config_file(
    "configs/single_model_overflow_off.json", transport=offline)
body = {"messages": [{"role": "user", "content": "Hello"}]}
response = app.handle(body, input_tokens=12)
assert response.status_code == 200
assert response.body["choices"][0]["message"]["content"] == "ok"
assert app.handle(body, input_tokens=1_048_577).status_code == 400
```

## Architecture

| Component | Responsibility |
| --- | --- |
| `overflow_policy.py` | Deployment, tenant, and request admission in the order described by the RFC. Header directives take precedence. Parsing removes only `metadata.fusion` from the supplied body. The orchestrator passes a copy. |
| `role_registry.py` | Priority, prompt plus output capacity, two-second probe cache, idle reservations, recursion guard, bounded single dispatch, and normalized OpenAI/Anthropic messages. |
| `_references.py` | Loads repository-local context, Gateway and sidecar modules under private names, with bytecode writes disabled for those imports. No changes to the Python search path. |
| `unified_ledger.py`, `unified_views.py` | Reuse native shell parsing, exchanges and shard rules. Virtual evidence uses half-open character offsets, line numbers and source hashes. Each expert receives a bounded JSON packet. |
| `coordinator.py`, `_rlm.py` | Request-local call keys, four hooks, sidecar planning and tool execution, one final writer, contract validation, role usage and latency. Only counts and fixed labels enter telemetry. |

**Native.** The primary writer receives the original history. Soft stall or an explicit `panel=True` can trigger advisory review. One trailing user memo is added only when it fits. The writer bypasses virtual indexing and sharding. A foreground call must still fit the chosen endpoint with its requested completion reserve.

**Overflow.** Disabled by default. If you configure a switch file, a missing, invalid or unreadable file closes admission. Relative switch paths resolve beside the configuration. Green fanout uses the configured green cap, with up to six sidecar workers. Yellow halves fanout to at most two and suppresses advisors. Red sheds by default. The orchestrator tracks its own concurrent overflow requests and accepts a pool-wide count from the caller.

The sidecar prepass can fit the cleaned request directly into the synthesizer. Otherwise Map-Reduce, RLM or hybrid extraction produces a virtual ledger. With parallel Map disabled, extraction runs serially. The planner gets one chance per distinct stall. Arbitration promotes only a matching verbatim quote from both reviewers. Other findings must cite existing evidence or abstain. Oversize Map digests are reduced with parent references. The final packet marks clipping and omissions. Only a validated final reply receives status 200. The API buffers the reply and does not stream.

## Integration details

- Keep [collective_context](collective_context/), the [Gateway runtime](../../cluster/gateway/v0948_next/) and [sidecar](../../cluster/over1m_sidecar/) in the checkout. The native views include the v0.10.1.1 [independent candidate packet helper](collective_context/proposal_review.py). Gateway memo reviews use their own packet format.
- Supply a trusted ingress `input_tokens` count including prompt overhead. Use `protocol="anthropic"` for Messages, `headers` for directives, and `deadline` as an absolute `time.monotonic()` value. Never forward arbitrary caller headers to endpoints.
- The single-model example disables overflow. The generic template supplies placeholder roles. The C550 example separates foreground and heavy pools and requires a switch file. All example URLs are placeholders. No credentials are supplied.
- For tests with probes inject both `transport(spec, payload, headers, timeout)` and `probe_transport(spec, timeout)`. Without injection, configured endpoints use the HTTP client. A timed-out custom callable that ignores its timeout can continue in a daemon thread. Results received after timeout are discarded.
- Four switches default to false. They are `enable_map_readers`, `enable_planner_unstick`, `enable_conflict_arbitration` and `enable_funnel_panel`. Request telemetry totals the usage reported by all completed calls, including discarded reviews. Missing usage and costs incurred after a timeout cannot be measured locally.

## Verification

The [offline tests](tests/) cover admission, dispatch, evidence and delivery. The deterministic A/B tests use the same scripted writer and synthetic sources exceeding 1,048,576 estimated tokens. Each completed simulated call reports seven tokens.

| Scenario | Single model | Unified |
| --- | --- | --- |
| Order → crate → conflicting signed value | Unresolved, 3 calls | Verified value 42, 7 calls |
| Empty RLM search | Two attempts, then `rlm_stalled` | Planner changes the query, retrieves 739, 7 calls |

These checks measure control flow and contract handling. They do not establish model accuracy, physical cache hit rates or production latency.
