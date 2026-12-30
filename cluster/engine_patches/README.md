# Optional MetaX C550 engine overlays

The routing stack also works with a separately managed OpenAI-compatible
engine. These Docker templates target **FlagOS vLLM 0.32 with the FL plugin**,
MetaX C550, and a Qwen4-35B-A3B multimodal W8A8 checkpoint with MTP weights.
The image, weights, tokenizer and drivers are separate prerequisites. The
files in [patch/](patch/) retain their upstream notices. Check the image's
package versions and exact source paths before applying the overlays.

## Prepare a host

Use a dedicated Linux host with MACA drivers, `/dev/dri`, `/dev/mxcd`, Docker,
and two GPUs per tensor-parallel replica. The sample placement assumes an
eight-GPU, dual-NUMA machine with 160 logical CPUs. Check `lscpu -e`, device
locality, available GPU pairs, host RAM and `df -h /dev/shm` before choosing
slots. Edit the GPU, NUMA and CPU masks together for a different topology.
Reserve additional memory for the CPU embedding tables, runtime and other
services. The heavy lane alone requests 160 GiB of native host KV storage.
With host IPC, size shared memory on the **host**.

Run from the repository root. Use a new deployment directory writable by the
operator. Set `ENGINE_IMAGE` to a reviewed image reference, preferably a digest,
with a shell entrypoint accepting `-c` and `/opt/conda/bin/vllm`. Supply the
checkpoint directory as `$ENGINE_BASE/model`, including `tokenizer-compat/`
and generation configuration. Verify that the quantization groups, ignored
layers, vocabulary and multimodal token IDs match the overlay.

```bash
export ENGINE_BASE=/opt/fusion-engine
: "${ENGINE_IMAGE:?Export the compatible image reference first}"
install -d "$ENGINE_BASE/patch" "$ENGINE_BASE/logs"
install -m 0644 cluster/engine_patches/patch/*.py "$ENGINE_BASE/patch/"
install -m 0644 cluster/engine_patches/config_qwen4_exp.template.json "$ENGINE_BASE/"
test -f "$ENGINE_BASE/model/config.json" && test -d "$ENGINE_BASE/model/tokenizer-compat"
```

Review the container permissions before use. The launchers enable host
networking, host IPC, unlimited memory locking, unconfined seccomp and
`--trust-remote-code`. Use only trusted images and model code. Model files,
configuration and Python overlays are read-only. Logs append under
`$ENGINE_BASE/logs/`. Restrict log access and set up rotation.

## Choose one layout per host

| Template | Slots and ports | Fast | Heavy | Docker restart |
| --- | --- | --- | --- | --- |
| [Local](launch_local_tp2.sh.template), node1 or node2 | a 19390, b 19400 | a | b | no |
| [Multi](launch_multi_tp2.sh.template) | a 19390, b 19400, c 19410, d 19420 | a, b, c | d | unless-stopped |

The local layout matches the [router template](../router/backup_router.template.json).
For multi, update peer names, metrics URLs, upstream shims and
`heavy_lane_peers` together. The default `FAST_KV_OFFLOAD_GB=0` avoids
write-through host transfers for short requests. With
`HEAVY_KV_OFFLOAD_GB=160` the heavy replica gets
`--kv-offloading-size 160 --kv-offloading-backend native`. L2 can retain
evicted prefix blocks for reuse. It does not change the **1,048,576-token**
sequence limit. Measure cache reuse, queue depth and time to first token
under your own workload.

Both templates bind to `127.0.0.1` by default. For multi, inject
`VLLM_API_KEY` through the process environment or provision a protected
`$ENGINE_BASE/.api-key` outside the checkout. Local requires the environment
variable when overriding `BIND_HOST` beyond loopback. Restrict Docker access
because administrators can inspect container environments. Keep remote
listeners behind network access controls, protect metrics separately, and
configure the remote shim with the same upstream credential.

**Drain the selected peer first.** Each invocation stops and replaces its
same-name container. Start one slot and check readiness before adding more.
Run only the command for the layout you chose. Omitting a slot selects `all`.

```bash
# Local example on node1. Use node2 for the other placement.
bash cluster/engine_patches/launch_local_tp2.sh.template node1 a
curl -fsS http://127.0.0.1:19390/health
curl -fsS http://127.0.0.1:19390/metrics | grep 'vllm:kv_cache_usage_perc'

# Alternative on a dedicated multi host, heavy slot only
bash cluster/engine_patches/launch_multi_tp2.sh.template d
curl -fsS http://127.0.0.1:19420/health
```

Readiness can take minutes during compilation. Check the append-only engine
log, then exercise `/v1/chat/completions` through the matching shim with
model `qwen4-35b-a3b-w8a8-mm-1m`. For a keyed engine, verify that the direct
API rejects a missing credential. Check a repeated prefix, a tool call and
an image on the canary before returning it to service.

## Read-only mount map

The [configuration overlay](config_qwen4_exp.template.json) maps to
`/models/model/config.json` and uses `Qwen4ExpForConditionalGeneration`.
The target paths below use these image-specific roots.

- `V` = `/opt/vllm/vllm`
- `F` = `/opt/qwen4-048-candidate/vllm-plugin-FL/vllm_fl`
- `G` = `/opt/qwen4-051b-candidate/FlagGems-vllm/src/flaggems_vllm`

| File under `patch/` | Container target | Function |
| --- | --- | --- |
| `qwen4_exp_qsa_metax.py` | `F/dispatch/backends/vendor/metax/patches/qwen4_exp_qsa_metax.py` | C550 split-K geometry and tile-max selection for QSA prefill and decode |
| `rejection_sampler_utils.py` | `V/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` | Guards speculative sampling with wide offsets, bounded indices and NaN masks |
| `fused_moe_v4.py` | `G/runtime/backend/_metax/ops/fused_moe.py` | TP2 W8A8 MoE dispatch tables and fused per-token INT8 quantization |
| `w8a8_linear.py` | `F/quantization/w8a8/linear.py` | Dynamic activation scaling, INT8 matrix multiply and empty-batch handling |
| `indexer_qsa.py` | `V/models/qwen4_exp/nvidia/indexer_qsa.py` | QSA side caches, native 1D rotary embedding and multimodal rotary handling |
| `deterministic_ragged_topk_2m.py` | `G/ops/deterministic_ragged_topk.py` and `G/runtime/backend/_metax/ops/deterministic_ragged_topk.py` | 32-bit ragged indices for up to 270,336 compressed columns, with distinct eager and graph paths |

MTP-3 requests three speculative tokens. The graph list includes sizes up
to `max_cudagraph_capture_size=96` to cover a batch of 24 sequences with
four positions each during verification. Defaults include
`MAX_BATCHED_TOKENS=8192`, 64 sequences, 0.84 GPU memory utilization,
180 seconds for model execution and 120 seconds for distributed operations.
Recheck memory headroom after changing these settings.

The FlagGems blacklist keeps the following operations out of generic dispatch.
In particular, the eager selection path checks that native `topk` is available.

```text
VLLM_FL_FLAGOS_BLACKLIST_APPEND=clone,linear,mm,mul,addmm,index,index_put_,index_select,true_divide,div,div_,true_divide_,topk,copy_,argmax,max.dim,full,full_like
```

## Roll back a drained slot

The following overrides take effect on relaunch without rebuilding the image.
Use just the relevant flags to isolate a regression. Prefill and decode
tile-max selectors default to `auto`. Setting either to `0` disables it.
A block width of 32 and a warp override of 0 restore the older prefill
geometry and table-selected warp count. Union selection defaults to off.

```bash
VLLM_FL_QSA_PREFILL_TILEMAX=0 VLLM_FL_QSA_DECODE_TILEMAX=0 \
VLLM_FL_QSA_PREFILL_UNION=off VLLM_FL_QSA_SPLITK_PREFILL_BN=32 \
VLLM_FL_QSA_SPLITK_PREFILL_WARPS=0 HEAVY_KV_OFFLOAD_GB=0 \
bash cluster/engine_patches/launch_local_tp2.sh.template node1 b
```

For a full rollback, relaunch the previous compatible image and checkpoint
with their known-good command and mounts. The flags above leave the six
Python overlays and MTP settings in place. Confirm health, model identity,
sampling and cache metrics before undraining. GPU compatibility and capacity
require validation on the target hardware.
