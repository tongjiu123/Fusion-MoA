# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 BAAI. All rights reserved.
#
# 2026-11-23 QSA prefill BLOCK_N candidate (BN16), MetaX C550 / Qwen3.8-Flash-Next.
#
# Sparse-attention splitk prefill BLOCK_N is now controlled by:
#   VLLM_FL_QSA_SPLITK_PREFILL_BN
#     unset / empty / invalid -> 16 (default = candidate, enforced here)
#     16                      -> 16 (candidate: smem 24576 B, 2 blocks/AP)
#     32                      -> 32 (rollback: smem 40960 B, 1 block/AP)
# The knob only affects NUM_SPLITS == 1 (prefill / verify single-split path).
# Decode (NUM_SPLITS > 1, e.g. 64) keeps the previous min(32, table BLOCK_N).
# NUM_TILES is recomputed from the effective BLOCK_N on both the launch and
# the JIT-warmup path. BLOCK_M = max(16, ...) and num_stages = 1 are kept.
# Rollback: start the service with VLLM_FL_QSA_SPLITK_PREFILL_BN=32 (no code
# edit needed); this file default is 16.
#
# 2026-11-23 op-003: prefill num_warps knob (MetaX C550 / Qwen3.8-Flash-Next).
#
#   VLLM_FL_QSA_SPLITK_PREFILL_WARPS
#     unset / 0 (default) -> do not intervene; whatever _select_config returned
#                            is used (bp > 2048 gives num_warps=1, which is
#                            ~3.2x slower than 2 at BLOCK_N=16 on C550)
#     2                   -> force num_warps=2 for NUM_SPLITS == 1 only
#     4                   -> force num_warps=4 for NUM_SPLITS == 1 only
#   Anything else (including 1/8/non-integers) logs a warning and means 0.
#   Decode / verify (NUM_SPLITS > 1) is never touched by this knob.
#   The same _patched() helper feeds both the launch and the JIT-warmup path,
#   so the forced value is identical in both.
#   Rollback: unset VLLM_FL_QSA_SPLITK_PREFILL_WARPS (or set 0) and restart;
#   no code edit needed. Full file rollback: restore
#   qwen4_exp_qsa_metax.py.pre-op003-warps.bak.

"""Make Qwen4Exp QSA Triton kernels MetaX C550 legal.

All MetaX-only; nothing in /opt/vllm is modified.

1. Indexer prefill shared memory: vLLM's "tuned on GB300" bf16 prefill path
   launches `_qsa_mqa_paged_prefill_kernel` with TILE_R=64, BLOCK_N=64,
   K_TILES=16, STAGES=2 -> 102400 B shared memory; C550 limit is 65536 B.
   Use TILE_R=16, STAGES=1 and recompute the launch grid (math unchanged).
2. Indexer decode MMA tile: `_qsa_mqa_paged_uniform_kernel` pads only
   `NUM_HEADS_PADDED = next_pow2(NUM_HEADS)`; with 4 indexer heads the second
   `tl.dot` has N=4, which MetaX MACA MMA rejects
   ("tm/tn and tk not meet condition"). Pad the constexpr to >= 16 via a
   JITFunction source update; the existing head mask zeroes padded heads and
   the reshape+sum over zeroed heads keeps logits bit-identical.
3. Sparse attention MMA tile: `_qsa_sparse_paged_gqa_splitk_kernel` uses
   `BLOCK_M = next_pow2(GROUP_SIZE)`; with GROUP_SIZE=4 the two `tl.dot`s have
   M=4, same MACA constraint. Force BLOCK_M>=16 and num_stages=1.

Every override applies to both entry points vLLM uses: normal launches
(`kernel[grid](...)`) and the JIT warmup registry (`kernel.warmup(...)`),
which runs `qwen4_exp_qsa_warmup.qwen4_exp_qsa_triton_warmup` whenever graph
mode (non-eager) enables JIT kernel warmup.

Installed from `ensure_patches()` in every worker before model instantiation.
"""

import hashlib
import logging
import os
from functools import wraps
from pathlib import Path

logger = logging.getLogger(__name__)

_TILE_R = 16
_STAGES = 1
_MIN_DOT_TILE = 16
# Verified selector/launch ABI, including vLLM's representative warmup.
_C550_PROFILE_OWNER_SHA256 = "6a41ab3e8af9f6579dd64c7c5b08364f2df558061a1d2a57cef74cb5c2ea18bb"

# Prefill/verify (NUM_SPLITS == 1) sparse-attention BLOCK_N.
_PREFILL_BN_ENV = "VLLM_FL_QSA_SPLITK_PREFILL_BN"
_PREFILL_BN_DEFAULT = 16
_PREFILL_BN_ALLOWED = (16, 32)


def _prefill_block_n():
    raw = os.environ.get(_PREFILL_BN_ENV)
    if raw is None or raw.strip() == "":
        return _PREFILL_BN_DEFAULT
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            "MetaX QSA: ignoring non-integer %s=%r; prefill BLOCK_N=%d",
            _PREFILL_BN_ENV, raw, _PREFILL_BN_DEFAULT,
        )
        return _PREFILL_BN_DEFAULT
    if val not in _PREFILL_BN_ALLOWED:
        logger.warning(
            "MetaX QSA: %s=%d unsupported %r; prefill BLOCK_N=%d",
            _PREFILL_BN_ENV, val, _PREFILL_BN_ALLOWED, _PREFILL_BN_DEFAULT,
        )
        return _PREFILL_BN_DEFAULT
    return val


# Prefill/verify (NUM_SPLITS == 1) sparse-attention num_warps (op-003).
# 0 = no intervention (default, keeps the upstream _select_config table).
_PREFILL_WARPS_ENV = "VLLM_FL_QSA_SPLITK_PREFILL_WARPS"
_PREFILL_WARPS_DEFAULT = 0
_PREFILL_WARPS_ALLOWED = (2, 4)


def _prefill_warps():
    raw = os.environ.get(_PREFILL_WARPS_ENV)
    if raw is None or raw.strip() == "":
        return _PREFILL_WARPS_DEFAULT
    try:
        val = int(raw.strip())
    except ValueError:
        logger.warning(
            "MetaX QSA: ignoring non-integer %s=%r; prefill num_warps untouched",
            _PREFILL_WARPS_ENV, raw,
        )
        return _PREFILL_WARPS_DEFAULT
    if val == _PREFILL_WARPS_DEFAULT:
        # explicit 0 == unset == no intervention, silently
        return _PREFILL_WARPS_DEFAULT
    if val not in _PREFILL_WARPS_ALLOWED:
        logger.warning(
            "MetaX QSA: %s=%d unsupported %r; prefill num_warps untouched",
            _PREFILL_WARPS_ENV, val, _PREFILL_WARPS_ALLOWED,
        )
        return _PREFILL_WARPS_DEFAULT
    return val


_LOGGED_SPLITK_CONFIGS = set()


def _log_splitk_effective(kwargs):
    """Log the effective (BLOCK_N, num_warps, NUM_TILES) once per variant."""
    block_m = int(kwargs.get("BLOCK_M", _MIN_DOT_TILE))
    block_n = int(kwargs.get("BLOCK_N", 32))
    warps = kwargs.get("num_warps")
    stages = int(kwargs.get("num_stages", _STAGES))
    num_tiles = kwargs.get("NUM_TILES")
    num_splits = int(kwargs.get("NUM_SPLITS", 1))
    head_dim = int(kwargs.get("HEAD_DIM", 256))
    smem = (
        block_m * head_dim * 2
        + stages * (head_dim * block_n * 2 + block_n * head_dim * 2)
    )
    key = (block_m, block_n, warps, stages, num_tiles, num_splits)
    if key in _LOGGED_SPLITK_CONFIGS:
        return
    _LOGGED_SPLITK_CONFIGS.add(key)
    logger.info(
        "MetaX QSA splitk effective (launch+warmup): BLOCK_M=%d BLOCK_N=%d "
        "num_warps=%s num_stages=%d NUM_TILES=%s NUM_SPLITS=%d HEAD_DIM=%d "
        "smem=%dB blocks_per_ap=%d | %s=%r %s=%r",
        block_m, block_n, warps, stages, num_tiles, num_splits, head_dim,
        smem, (65536 // smem) if smem else 0,
        _PREFILL_BN_ENV, os.environ.get(_PREFILL_BN_ENV),
        _PREFILL_WARPS_ENV, os.environ.get(_PREFILL_WARPS_ENV),
    )


def _metax_prefill_logits(
    q,
    k_cache,
    page_table,
    query_start_loc,
    visible_blocks,
    logits_workspace,
    max_query_len,
    logits_width,
    query_offset,
    num_queries,
):
    import triton

    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )

    TILE_R = _TILE_R
    STAGES = _STAGES
    num_warps = 4
    BLOCK_N = 64
    K_TILES = 16
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    qsa_indexer._qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        num_warps=num_warps,
    )
    return logits


class _StagesOneKernel:
    """Force STAGES=1 for an existing triton JITFunction (launch and warmup)."""

    def __init__(self, kernel):
        self._kernel = kernel

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs["STAGES"] = _STAGES
            return self._kernel[grid](*args, **kwargs)

        return launch

    def warmup(self, *args, **kwargs):
        kwargs["STAGES"] = _STAGES
        return self._kernel.warmup(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _qsa_c550_profile_selector(select_config, full64_bn16, mixed8192_warps2):
    @wraps(select_config)
    def select(num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8=False):
        block_n, warps, tiles, splits = cfg = select_config(
            num_rows, num_kv_heads, use_prefill_config, num_columns, is_fp8
        )
        if is_fp8 or num_kv_heads != 1 or num_columns != 2051:
            return cfg
        if full64_bn16 and not use_prefill_config and num_rows == 64:
            if (block_n, warps, splits) == (32, 1, 8):
                return 16, warps, -(-num_columns // 16), splits
        # C550 large-prefill: upstream table gives warps=1 for base_programs > 2048.
        # Apply the verified warps=2 preset to every large prefill chunk, not
        # only the exact num_rows==8192 capture shape (real chunks are 7425-7473).
        if mixed8192_warps2 and use_prefill_config and num_rows * num_kv_heads > 2048:
            if (block_n, warps, splits) == (32, 1, 1):
                return block_n, 2, tiles, splits
        return cfg

    return select


def _qwen4_35b_c550_launch(kwargs):
    return (
        kwargs["GROUP_SIZE"] == kwargs["NUM_QUERY_HEADS"] == 8
        and kwargs["HEAD_DIM"] == 256
        and kwargs["PAGE_SIZE"] == 1056
        and kwargs["PAGE_TABLE_WIDTH"] in (48, 64)
        and kwargs["TOPK"] == 2051
        and not kwargs["IS_FP8"]
    )


class _PadBlockMKernel:
    """Force BLOCK_M (MMA M tile) to >=16 and num_stages=1."""

    def __init__(self, kernel, full64_bn16=False, mixed8192_warps2=False):
        self._kernel = kernel
        self._full64_bn16 = full64_bn16
        self._mixed8192_warps2 = mixed8192_warps2
        self._logged_profile_launches = set()

    @staticmethod
    def _patched(kwargs, full64_bn16=False, mixed8192_warps2=False):
        # MetaX C550: MMA needs M>=16, and shared memory is 64KiB, so the
        # paged K/V tiles must stay at BLOCK_N<=32 (BLOCK_M=16, BLOCK_N=64,
        # HEAD_DIM=256 needs 72KiB). NUM_TILES is derived from the new
        # BLOCK_N because the kernel tile loop bounds its columns by it.
        block_n = int(kwargs.get("BLOCK_N", 32))
        # BN16 candidate: single-split prefill also fits BLOCK_N=16
        # (smem 24576 B <= 32768 B -> 2 blocks/AP); decode keeps 32.
        num_splits = int(kwargs.get("NUM_SPLITS", 1))
        # These two combinations only arise from the verified selector on this
        # MetaX provider. Keep the stock settings for other layer/cache layouts.
        if full64_bn16 and block_n == 16 and num_splits == 8:
            if not _qwen4_35b_c550_launch(kwargs):
                block_n = 32
        if mixed8192_warps2 and block_n == 32 and num_splits == 1:
            if kwargs.get("num_warps") == 2 and not _qwen4_35b_c550_launch(kwargs):
                kwargs["num_warps"] = 1
        if num_splits == 1:
            new_bn = min(_prefill_block_n(), block_n)
        else:
            new_bn = min(32, block_n)
        kwargs["BLOCK_M"] = max(
            _MIN_DOT_TILE, int(kwargs.get("BLOCK_M", _MIN_DOT_TILE))
        )
        kwargs["BLOCK_N"] = new_bn
        kwargs["num_stages"] = _STAGES
        # op-003: single-split prefill may force num_warps (decode untouched).
        forced_warps = _prefill_warps()
        if num_splits == 1 and forced_warps:
            kwargs["num_warps"] = forced_warps
        ptw = kwargs.get("PAGE_TABLE_WIDTH")
        ps = kwargs.get("PAGE_SIZE")
        if ptw is not None and ps is not None:
            num_columns = int(ptw) * int(ps)
            kwargs["NUM_TILES"] = -(-num_columns // new_bn)
        # Same helper is called from both launch and warmup -> identical value.
        _log_splitk_effective(kwargs)
        return kwargs

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            params = self._patched(kwargs, self._full64_bn16, self._mixed8192_warps2)
            profile = None
            if self._full64_bn16 and grid == (64, 1, 8) and params["BLOCK_N"] == 16:
                profile = "full64-bn16"
            if self._mixed8192_warps2 and grid == (8192, 1, 1):
                if params["BLOCK_N"] == 16 and params["num_warps"] == 2:
                    profile = "mixed8192-warps2"
            if (
                self._mixed8192_warps2
                and profile is None
                and grid[0] > 2048
                and params["NUM_SPLITS"] == 1
                and params["BLOCK_N"] == 16
                and params["num_warps"] == 2
            ):
                profile = "large-prefill-warps2"
            if profile and profile not in self._logged_profile_launches:
                self._logged_profile_launches.add(profile)
                logger.info(
                    "MetaX C550 QSA active launch: preset=%s pid=%d grid=%s "
                    "block_n=%d splits=%d warps=%d",
                    profile, os.getpid(), grid, params["BLOCK_N"], params["NUM_SPLITS"],
                    params["num_warps"],
                )
            if (
                profile == "mixed8192-warps2"
                and (
                    params["PAGE_TABLE_WIDTH"] == 48
                    or (params["PAGE_TABLE_WIDTH"] == 64 and _paired_prefix_64)
                )
                and _paired_prefix is not None
            ):
                handled, result = _paired_prefix.launch_if_bound(grid, args, params)
                if handled:
                    return result
            return self._kernel[grid](*args, **params)

        return launch

    def warmup(self, *args, **kwargs):
        return self._kernel.warmup(
            *args, **self._patched(kwargs, self._full64_bn16, self._mixed8192_warps2)
        )

    def __getattr__(self, name):
        return getattr(self._kernel, name)


def _pad_uniform_kernel_heads(qsa_indexer) -> bool:
    kernel = qsa_indexer._qsa_mqa_paged_uniform_kernel
    old = "NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)"
    new = (
        "NUM_HEADS_PADDED: tl.constexpr = "
        "max(16, triton.next_power_of_2(NUM_HEADS))"
    )
    source = kernel.src
    if new in source:
        return True
    if old not in source:
        raise RuntimeError(
            "Qwen4Exp QSA uniform kernel changed; revalidate MetaX NUM_HEADS pad"
        )
    if getattr(kernel, "device_caches", None):
        raise RuntimeError(
            "Qwen4Exp QSA uniform kernel already compiled; install MetaX pad earlier"
        )
    kernel._unsafe_update_src(source.replace(old, new, 1))
    kernel._metax_padded_heads = True
    return True


_paired_prefix = None
_paired_prefix_64 = False


def _supports_c550_profiles(platform, qsa_owner):
    if getattr(platform, "vendor_name", None) != "metax":
        return False
    import torch

    try:
        return (
            torch.cuda.get_device_name() == "MetaX C550"
            and hashlib.sha256(Path(qsa_owner.__file__).read_bytes()).hexdigest()
            == _C550_PROFILE_OWNER_SHA256
        )
    except (AttributeError, AssertionError, OSError, RuntimeError, NotImplementedError):
        return False


# Opt7 only replaces the eager prefill selector. The original selector still
# calls the MetaX logits shim and the verified deterministic TopK bridge.
_OPT7_PREFIX = "VLLM_FL_QSA_PREFILL_"
_OPT7_GROUP_G = 16
_OPT7_MAX_SUPPORTED_COLS = 270336
_OPT7_WARNED = set()
_OPT7_LOGGED = set()


def _opt7_warn_once(name, raw, default):
    key = (name, raw)
    if key not in _OPT7_WARNED:
        _OPT7_WARNED.add(key)
        logger.warning("MetaX QSA Opt7 ignoring %s=%r, using %s", name, raw, default)


def _opt7_env(name, default, allowed=None):
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if isinstance(default, int):
        try:
            number = int(value)
        except ValueError:
            number = 0
        if number > 0 and (allowed is None or number in allowed):
            return number
    elif value in allowed:
        return value
    _opt7_warn_once(name, raw, default)
    return default


def _opt7_setting():
    mode = _opt7_env(
        _OPT7_PREFIX + "TILEMAX", "auto", ("0", "off", "1", "auto", "v1", "v2", "direct")
    )
    return {"1": "auto", "0": "off"}.get(mode, mode)


def _opt7_config():
    return (
        _opt7_env(_OPT7_PREFIX + "TILEMAX_DTYPE", "fp32", ("fp32", "fp16")),
        _opt7_env(_OPT7_PREFIX + "TILEMAX_V2_MIN_COLS", 131072),
        _opt7_env(_OPT7_PREFIX + "RESCORE_TILES_PER_CTA", 16, (4, 8, 16, 32)),
        _opt7_env(_OPT7_PREFIX + "RESCORE_WARPS", 2, (2, 4)),
    )


def _native_torch_topk_safe():
    # Same guard as deterministic_ragged_topk_2m. Check on each dispatch in
    # case FlagGems was registered after the module was first imported.
    blacklist = os.getenv("VLLM_FL_FLAGOS_BLACKLIST_APPEND", "")
    if "topk" in {op.strip() for op in blacklist.split(",")}:
        return True
    try:
        import flag_gems
    except ModuleNotFoundError as exc:
        return exc.name == "flag_gems"
    except Exception:
        return False
    return getattr(flag_gems, "current_work_registrar", None) is None


def _opt7_logits_width(max_seq_len, compress_ratio, page_table_width, page_size):
    # Match the owner's two ceiling divisions and final page-capacity clamp.
    quantum = compress_ratio * 64
    rounded = ((max_seq_len + quantum - 1) // quantum) * 64
    return min(max(64, rounded), page_table_width * page_size)


def _opt7_mode(mode, logits_width, block_topk, v2_min_cols):
    if mode in ("off", "0"):
        return "off"
    if logits_width <= block_topk * _OPT7_GROUP_G or mode == "direct":
        return "direct"
    if mode in ("v1", "v2"):
        return mode
    return "v2" if logits_width > v2_min_cols else "v1"


def _opt7_workspace_widths(mode, logits_width, block_topk):
    """Widths of the reusable logits, tile maxima and candidate scores."""
    logits = 0 if mode == "v2" else logits_width
    if mode == "direct":
        return logits, 0, 0
    return logits, (logits_width + 15) // 16, block_topk * _OPT7_GROUP_G


def _opt7_row_bytes(mode, logits_width, block_topk, element_size):
    widths = _opt7_workspace_widths(mode, logits_width, block_topk)
    # Also leave room for the K-wide torch results and index reconstruction
    # (int64 TopK indices and positions, int32 ids, offsets and natural rows).
    return sum(widths) * element_size + 48 * block_topk + 16


def _opt7_rows_per_chunk(rows, row_bytes, max_logits_bytes):
    count = min(rows, max_logits_bytes // row_bytes)
    if count >= _TILE_R:
        count -= count % _TILE_R
    return max(1, count)


def _opt7_max_logits_bytes(envs):
    name = "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"
    if name in os.environ:
        mb = _opt7_env(name, 512)
    else:
        mb = getattr(envs, name, 512)
        if not isinstance(mb, int) or mb < 1:
            _opt7_warn_once(name, str(mb), 512)
            mb = 512
    return mb * 1024 * 1024


def _opt7_rows_per_dot(num_heads, head_dim):
    # The production 4x128 geometry consumes a full TILE_R. For larger
    # geometries subdivide the same row tile so (64 keys + R*H queries)
    # occupy at most 48 KiB even at D=256, with a single pipeline stage.
    padded_heads = 1 << (num_heads - 1).bit_length()
    return min(_TILE_R, (32 if head_dim > 128 else 64) // padded_heads)


def _opt7_token_to_req(query_start_loc, rows, num_reqs):
    import torch

    rel_qsl = query_start_loc - query_start_loc[0]
    row_ids = torch.arange(rows, device=rel_qsl.device, dtype=rel_qsl.dtype)
    return torch.bucketize(row_ids, rel_qsl[1:], right=True).to(torch.int32).clamp_(
        max=num_reqs - 1
    )


def _opt7_eligible(q, k_cache, page_table, query_start_loc, visible_blocks,
                   token_topk, compress_ratio, max_query_len, block_indices):
    import torch

    if (
        q.device.type != "cuda"
        or any(t.device != q.device for t in (
            k_cache, page_table, query_start_loc, visible_blocks, block_indices
        ))
        or q.dtype != k_cache.dtype
        or q.dtype not in (torch.bfloat16, torch.float16)
        or compress_ratio <= 0 or token_topk % compress_ratio != 0
        or not 1 <= token_topk // compress_ratio <= 512
        or q.ndim != 3 or not 1 <= q.shape[1] <= 16 or not 16 <= q.shape[2] <= 256
        or k_cache.ndim != 4 or k_cache.shape[2:] != (1, q.shape[2])
        or page_table.ndim != 2 or page_table.shape[0] < 1
        or max_query_len <= 0
        or query_start_loc.shape != (page_table.shape[0] + 1,)
        or visible_blocks.shape != (q.shape[0],)
        or block_indices.shape != (q.shape[0], token_topk // compress_ratio)
        or block_indices.dtype != torch.int32 or visible_blocks.dtype != torch.int32
        or page_table.dtype not in (torch.int32, torch.int64)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or any(t.stride(-1) != 1 for t in (
            q, k_cache, page_table, query_start_loc, visible_blocks
        ))
        or torch.cuda.current_device() != q.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    return _native_torch_topk_safe()


# Allow inspecting and testing configuration without a vLLM/Triton install.
try:
    import vllm
except ModuleNotFoundError as exc:
    if exc.name != "vllm":
        raise
    vllm = None


if vllm is not None:
    from vllm.triton_utils import tl, triton

    @triton.jit(do_not_specialize=["num_rows", "query_offset"])
    def _opt7_prefill_score_tilemax_kernel(
        q_ptr, k_cache_ptr, page_table_ptr, query_start_loc_ptr, visible_blocks_ptr,
        logits_ptr, tile_max_ptr,
        stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
        stride_table_req, stride_logits_row, stride_tile_row,
        num_rows, query_offset, logits_width, num_tiles_total,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        TILE_R: tl.constexpr, ROW_SPLITS: tl.constexpr, BLOCK_N: tl.constexpr,
        GROUP_G: tl.constexpr, K_TILES: tl.constexpr, STAGES: tl.constexpr,
        WRITE_LOGITS: tl.constexpr, WRITE_TILE_MAX: tl.constexpr,
        CLAMP_FP16: tl.constexpr,
    ):
        R: tl.constexpr = TILE_R // ROW_SPLITS
        GROUPS_PER_BN: tl.constexpr = BLOCK_N // GROUP_G
        NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
        BLOCK_D: tl.constexpr = triton.next_power_of_2(HEAD_DIM)
        request = tl.program_id(0).to(tl.int64)
        query_base = tl.load(query_start_loc_ptr).to(tl.int64)
        start = tl.load(query_start_loc_ptr + request).to(tl.int64) - query_base
        end = tl.load(query_start_loc_ptr + request + 1).to(tl.int64) - query_base
        query_start = query_offset.to(tl.int64)
        request_end = tl.minimum(end, query_start + num_rows)
        row_start = tl.maximum(start, query_start) + tl.program_id(1).to(tl.int64) * R
        if row_start >= request_end:
            return

        abs_rows = row_start + tl.arange(0, R).to(tl.int64)
        rows = abs_rows - query_start
        valid_rows = abs_rows < request_end
        visible = tl.load(visible_blocks_ptr + abs_rows, mask=valid_rows, other=0)
        max_visible = tl.minimum(tl.max(visible, axis=0), logits_width)
        k_tile_start = tl.program_id(2) * K_TILES
        k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(logits_width, BLOCK_N))
        live_end = tl.maximum(
            k_tile_start, tl.minimum(k_tile_end, tl.cdiv(max_visible, BLOCK_N))
        )
        column_offsets = tl.arange(0, BLOCK_N)
        group_offsets = tl.arange(0, GROUPS_PER_BN)
        # TopK sees the entire row, including the inactive suffix of a
        # partially live CTA. Never leave stale scores from a previous chunk.
        for tile in tl.range(live_end, k_tile_end, num_stages=STAGES):
            if WRITE_LOGITS:
                cols = tile * BLOCK_N + column_offsets
                tl.store(
                    logits_ptr + rows[None, :] * stride_logits_row
                    + cols[:, None].to(tl.int64),
                    float("-inf"),
                    mask=valid_rows[None, :] & (cols[:, None] < logits_width),
                )
            if WRITE_TILE_MAX:
                ids = tile * GROUPS_PER_BN + group_offsets
                tl.store(
                    tile_max_ptr + rows[None, :] * stride_tile_row
                    + ids[:, None].to(tl.int64),
                    float("-inf"),
                    mask=valid_rows[None, :] & (ids[:, None] < num_tiles_total),
                )
        if k_tile_start * BLOCK_N >= max_visible:
            return

        dims = tl.arange(0, BLOCK_D).to(tl.int64)
        m = tl.arange(0, R * NUM_HEADS_PADDED)
        q_rows = row_start + (m // NUM_HEADS_PADDED).to(tl.int64)
        heads = (m % NUM_HEADS_PADDED).to(tl.int64)
        query = tl.load(
            q_ptr + q_rows[None, :] * stride_q_row
            + heads[None, :] * stride_q_head + dims[:, None],
            mask=(heads[None, :] < NUM_HEADS) & (q_rows[None, :] < request_end)
            & (dims[:, None] < HEAD_DIM),
            other=0.0,
        )
        for tile in tl.range(k_tile_start, live_end, num_stages=STAGES):
            columns = tile * BLOCK_N + column_offsets
            live = columns < max_visible
            physical_page = tl.load(
                page_table_ptr + request * stride_table_req
                + (columns // PAGE_SIZE).to(tl.int64),
                mask=live, other=0,
            )
            keys = tl.load(
                k_cache_ptr + physical_page[:, None].to(tl.int64) * stride_cache_block
                + (columns % PAGE_SIZE)[:, None].to(tl.int64) * stride_cache_token
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0, eviction_policy="evict_first",
            )
            scores = tl.dot(keys, query, out_dtype=tl.float32)
            # Preserve NaNs through ReLU even on backends whose max ignores
            # NaNs. Padded heads must never contribute, including for NaN K.
            scores = tl.where((heads[None, :] >= NUM_HEADS) | (scores < 0.0), 0.0, scores)
            score = tl.sum(tl.reshape(scores, (BLOCK_N, R, NUM_HEADS_PADDED)), axis=2)
            if CLAMP_FP16:
                score = tl.where(score != score, float("inf"), tl.minimum(score, 65504.0))
            else:
                score = tl.where(score != score, float("inf"), score)
            in_bounds = (columns[:, None] < visible[None, :]) & (columns[:, None] < logits_width)
            score = tl.where(in_bounds, score, float("-inf"))
            if WRITE_LOGITS:
                tl.store(
                    logits_ptr + rows[None, :] * stride_logits_row
                    + columns[:, None].to(tl.int64),
                    score,
                    mask=valid_rows[None, :] & (columns[:, None] < logits_width),
                )
            if WRITE_TILE_MAX:
                score_g = tl.reshape(score, (GROUPS_PER_BN, GROUP_G, R))
                tmax = tl.max(score_g, axis=1)
                t_ids = tile * GROUPS_PER_BN + group_offsets
                tl.store(
                    tile_max_ptr + rows[None, :] * stride_tile_row
                    + t_ids[:, None].to(tl.int64),
                    tmax,
                    mask=valid_rows[None, :] & (t_ids[:, None] < num_tiles_total),
                )

    @triton.jit
    def _opt7_gather_winning_tiles_kernel(
        logits_ptr, win_tiles_ptr, cand_scores_ptr, logits_width, block_topk,
        TILES_PER_CTA: tl.constexpr, GROUP_G: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        t_offs = tl.program_id(1) * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
        valid_t = t_offs < block_topk
        tile_ids = tl.load(
            win_tiles_ptr + row * block_topk + t_offs.to(tl.int64),
            mask=valid_t, other=0,
        )
        g_offs = tl.arange(0, GROUP_G)
        cols = tile_ids[:, None] * GROUP_G + g_offs[None, :]
        scores = tl.load(
            logits_ptr + row * logits_width + cols.to(tl.int64),
            mask=valid_t[:, None] & (cols < logits_width), other=float("-inf"),
        )
        tl.store(
            cand_scores_ptr + (row * block_topk + t_offs[:, None].to(tl.int64)) * GROUP_G
            + g_offs[None, :].to(tl.int64),
            scores, mask=valid_t[:, None],
        )

    @triton.jit(do_not_specialize=["query_offset"])
    def _opt7_rescore_winning_tiles_kernel(
        q_ptr, k_cache_ptr, page_table_ptr, token_to_req_ptr, visible_blocks_ptr,
        win_tiles_ptr, cand_scores_ptr,
        stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
        stride_table_req, query_offset, logits_width, block_topk,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        TILES_PER_CTA: tl.constexpr, GROUP_G: tl.constexpr,
        SINGLE_REQ: tl.constexpr, CLAMP_FP16: tl.constexpr,
    ):
        STEP_TILES: tl.constexpr = 4
        BLOCK_M: tl.constexpr = STEP_TILES * GROUP_G
        LOOP_ITERS: tl.constexpr = TILES_PER_CTA // STEP_TILES
        NUM_HEADS_PADDED: tl.constexpr = max(16, triton.next_power_of_2(NUM_HEADS))
        BLOCK_D: tl.constexpr = triton.next_power_of_2(HEAD_DIM)
        row = tl.program_id(0).to(tl.int64)
        abs_row = row + query_offset
        if SINGLE_REQ:
            table = page_table_ptr
        else:
            req = tl.load(token_to_req_ptr + abs_row).to(tl.int64)
            table = page_table_ptr + req * stride_table_req
        vis = tl.load(visible_blocks_ptr + abs_row)
        dims = tl.arange(0, BLOCK_D).to(tl.int64)
        heads = tl.arange(0, NUM_HEADS_PADDED).to(tl.int64)
        query = tl.load(
            q_ptr + abs_row * stride_q_row + heads[None, :] * stride_q_head
            + dims[:, None],
            mask=(heads[None, :] < NUM_HEADS) & (dims[:, None] < HEAD_DIM),
            other=0.0,
        )
        # Keep one padded query in the CTA across all 64-key dot products.
        first_tile = tl.program_id(1) * TILES_PER_CTA
        lanes = tl.arange(0, BLOCK_M)
        for it in range(0, LOOP_ITERS):
            start = first_tile + it * STEP_TILES
            t_offs = start + tl.arange(0, STEP_TILES)
            tile_ids = tl.load(
                win_tiles_ptr + row * block_topk + t_offs.to(tl.int64),
                mask=t_offs < block_topk, other=0,
            )
            cols = tl.reshape(
                tile_ids[:, None] * GROUP_G + tl.arange(0, GROUP_G)[None, :],
                (BLOCK_M,),
            )
            valid_t = start + lanes // GROUP_G < block_topk
            live = valid_t & (cols < vis) & (cols < logits_width)
            physical_page = tl.load(
                table + (cols // PAGE_SIZE).to(tl.int64),
                mask=live, other=0,
            )
            keys = tl.load(
                k_cache_ptr + physical_page[:, None].to(tl.int64) * stride_cache_block
                + (cols % PAGE_SIZE)[:, None].to(tl.int64) * stride_cache_token
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0, eviction_policy="evict_first",
            )
            scores = tl.dot(keys, query, out_dtype=tl.float32)
            scores = tl.where((heads[None, :] >= NUM_HEADS) | (scores < 0.0), 0.0, scores)
            score = tl.sum(scores, axis=1)
            if CLAMP_FP16:
                score = tl.where(score != score, float("inf"), tl.minimum(score, 65504.0))
            else:
                score = tl.where(score != score, float("inf"), score)
            score = tl.where(live, score, float("-inf"))
            tl.store(
                cand_scores_ptr + (row * block_topk + start) * GROUP_G
                + lanes.to(tl.int64),
                score, mask=valid_t,
            )


def _opt7_select_chunk(
    q, k_cache, page_table, query_start_loc, visible_blocks, max_query_len,
    token_to_req, query_offset, num_rows, logits_width, block_topk,
    logits, tile_max, cand_scores, clamp_fp16, tiles_per_cta, rescore_warps,
):
    import torch

    # In a discarded tile every element is <= the K-th largest tile max,
    # and the K winning tiles each contain a witness at least that large.
    # Hence their union contains an exact top-K multiset, even across ties.
    num_tiles = triton.cdiv(logits_width, _OPT7_GROUP_G)
    rows_per_dot = _opt7_rows_per_dot(q.shape[1], q.shape[2])
    score_grid = (
        page_table.shape[0],
        triton.cdiv(min(num_rows, max_query_len), rows_per_dot),
        triton.cdiv(logits_width, 64 * 64),
    )
    _opt7_prefill_score_tilemax_kernel[score_grid](
        q, k_cache, page_table, query_start_loc, visible_blocks, logits, tile_max,
        *q.stride()[:-1], *k_cache.stride()[:2], page_table.stride(0),
        logits_width, num_tiles, num_rows, query_offset, logits_width, num_tiles,
        PAGE_SIZE=k_cache.shape[1], NUM_HEADS=q.shape[1], HEAD_DIM=q.shape[2],
        TILE_R=_TILE_R, ROW_SPLITS=_TILE_R // rows_per_dot,
        BLOCK_N=64, GROUP_G=_OPT7_GROUP_G, K_TILES=64, STAGES=_STAGES,
        WRITE_LOGITS=logits is not None, WRITE_TILE_MAX=tile_max is not None,
        CLAMP_FP16=clamp_fp16, num_warps=4, num_stages=_STAGES,
    )
    if tile_max is None:
        return torch.topk(
            logits[:num_rows], block_topk, dim=-1, largest=True, sorted=False
        ).indices.to(torch.int32)

    win_tiles = torch.topk(
        tile_max[:num_rows], block_topk, dim=-1, largest=True, sorted=False
    ).indices.to(torch.int32)
    if logits is not None:
        grid = (num_rows, triton.cdiv(block_topk, 4))
        _opt7_gather_winning_tiles_kernel[grid](
            logits, win_tiles, cand_scores, logits_width, block_topk,
            TILES_PER_CTA=4, GROUP_G=_OPT7_GROUP_G, num_warps=4, num_stages=_STAGES,
        )
    else:
        grid = (num_rows, triton.cdiv(block_topk, tiles_per_cta))
        _opt7_rescore_winning_tiles_kernel[grid](
            q, k_cache, page_table, token_to_req, visible_blocks, win_tiles, cand_scores,
            *q.stride()[:-1], *k_cache.stride()[:2], page_table.stride(0),
            query_offset, logits_width, block_topk,
            PAGE_SIZE=k_cache.shape[1], NUM_HEADS=q.shape[1], HEAD_DIM=q.shape[2],
            TILES_PER_CTA=tiles_per_cta, GROUP_G=_OPT7_GROUP_G,
            SINGLE_REQ=page_table.shape[0] == 1, CLAMP_FP16=clamp_fp16,
            num_warps=rescore_warps, num_stages=_STAGES,
        )

    local_idx = torch.topk(
        cand_scores[:num_rows], block_topk, dim=-1, largest=True, sorted=False
    ).indices
    win_pos = local_idx >> 4
    col_off = (local_idx & 15).to(torch.int32)
    return (torch.gather(win_tiles, 1, win_pos) << 4) | col_off


def _opt7_qsa_select_paged_prefill(
    q, k_cache, page_table, query_start_loc, visible_blocks, token_topk,
    compress_ratio, max_query_len, block_indices, max_seq_len,
):
    """Eager-only, bounded prefill selection. Never read tensor data on the host."""
    if q.ndim and q.shape[0] == 0:
        return

    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    args = (
        q, k_cache, page_table, query_start_loc, visible_blocks, token_topk,
        compress_ratio, max_query_len, block_indices,
    )
    setting = _opt7_setting()
    if setting == "off" or not _opt7_eligible(*args):
        return qsa_indexer._fl_qsa_original_select_paged_prefill(*args, max_seq_len)

    import torch

    rows = q.shape[0]
    block_topk = token_topk // compress_ratio
    logits_width = _opt7_logits_width(
        max_seq_len, compress_ratio, page_table.shape[1], k_cache.shape[1]
    )
    if not 0 < logits_width <= _OPT7_MAX_SUPPORTED_COLS:
        return qsa_indexer._fl_qsa_original_select_paged_prefill(*args, max_seq_len)

    dtype, v2_min_cols, tiles_per_cta, rescore_warps = _opt7_config()
    mode = _opt7_mode(setting, logits_width, block_topk, v2_min_cols)
    clamp_fp16 = dtype == "fp16"
    score_dtype = torch.float16 if clamp_fp16 else torch.float32
    element_size = 2 if clamp_fp16 else 4
    max_logits_bytes = _opt7_max_logits_bytes(qsa_indexer.envs)
    row_bytes = _opt7_row_bytes(mode, logits_width, block_topk, element_size)
    if row_bytes > max_logits_bytes:
        # A 1 MiB limit cannot fit one full-width FP32 row near 1M.
        # V2 always fits at least one row for every supported width and K.
        _opt7_warn_once("workspace mode", mode, "v2")
        mode = "v2"
        row_bytes = _opt7_row_bytes(mode, logits_width, block_topk, element_size)
    rows_per_chunk = _opt7_rows_per_chunk(rows, row_bytes, max_logits_bytes)

    config = (mode, dtype, v2_min_cols)
    if config not in _OPT7_LOGGED:
        _OPT7_LOGGED.add(config)
        logger.info(
            "MetaX QSA Opt7 active mode=%s dtype=%s v2_min_cols=%d width=%d "
            "rows_per_chunk=%d rescore_tiles_per_cta=%d rescore_warps=%d",
            *config, logits_width, rows_per_chunk, tiles_per_cta, rescore_warps,
        )

    # Allocate each active score buffer once. In V2 logits is always None.
    need_scores = logits_width > block_topk
    logits, tile_max, cand_scores = (
        q.new_empty((rows_per_chunk, width), dtype=score_dtype)
        if need_scores and width else None
        for width in _opt7_workspace_widths(mode, logits_width, block_topk)
    )
    token_to_req = None
    if mode == "v2" and page_table.shape[0] > 1:
        token_to_req = _opt7_token_to_req(query_start_loc, rows, page_table.shape[0])

    ranks = torch.arange(block_topk, device=q.device, dtype=torch.int32).unsqueeze(0)
    for start in range(0, rows, rows_per_chunk):
        count = min(rows_per_chunk, rows - start)
        chunk = slice(start, start + count)
        clamped = visible_blocks[chunk].clamp(min=0, max=logits_width)
        natural = torch.where(ranks < clamped.unsqueeze(1), ranks, -1)
        if not need_scores:
            # Even torch.topk cannot request K from a matrix narrower than K.
            block_indices[chunk].copy_(natural)
            continue
        sel_cols = _opt7_select_chunk(
            q, k_cache, page_table, query_start_loc, visible_blocks, max_query_len,
            token_to_req, start, count, logits_width, block_topk, logits, tile_max,
            cand_scores, clamp_fp16, tiles_per_cta, rescore_warps,
        )
        block_indices[chunk].copy_(
            torch.where((clamped <= block_topk).unsqueeze(1), natural, sel_cols)
        )


def _install_opt7(qsa_indexer):
    if not hasattr(qsa_indexer, "_fl_qsa_original_select_paged_prefill"):
        qsa_indexer._fl_qsa_original_select_paged_prefill = qsa_indexer.qsa_select_paged_prefill
    qsa_indexer.qsa_select_paged_prefill = _opt7_qsa_select_paged_prefill


# Opt9: parallel decode selection. Opt8 and Opt9 read settings on dispatch,
# so disabling either hook immediately restores the saved eager entry point.
_OPT9_PREFIX = "VLLM_FL_QSA_DECODE_"
_OPT8_PREFIX = "VLLM_FL_QSA_PREFILL_UNION"
_QSA_WARNED = set()
_OPT9_LOGGED = set()
_OPT9_WARMUP_LOGGED = set()
_OPT8_PROBE_CALLS = 0
_OPT8_PROBE_LIMIT = 20


def _qsa_env(name, default, allowed=None, minimum=1):
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if isinstance(default, int):
        try:
            number = int(value)
        except ValueError:
            number = 0
        if number >= minimum and (allowed is None or number in allowed):
            return number
    else:
        value = {"0": "off", "1": "auto"}.get(value, value)
        if value in allowed:
            return value
    key = (name, raw)
    if key not in _QSA_WARNED:
        _QSA_WARNED.add(key)
        logger.warning("MetaX QSA ignoring %s=%r, using %s", name, raw, default)
    return default


def _opt9_setting():
    return _qsa_env(_OPT9_PREFIX + "TILEMAX", "auto", ("off", "auto", "v2"))


def _opt9_config():
    return (
        _qsa_env(_OPT9_PREFIX + "TILEMAX_MIN_COLS", 16384),
        _qsa_env(_OPT9_PREFIX + "RESCORE_TILES_PER_CTA", 32, (4, 8, 16, 32)),
        _qsa_env(_OPT9_PREFIX + "RESCORE_WARPS", 4, (2, 4)),
    )


def _opt9_tiles_per_prog(num_requests, num_tiles):
    target = 32 if num_requests <= 4 else (64 if num_requests <= 12 else 128)
    return min(target, 1 << max(4, num_tiles.bit_length() - 1))


def _opt9_eligible(q, k_cache, page_table, visible_blocks, token_topk,
                   compress_ratio, decode_query_len, block_indices):
    import torch

    if (
        q.device.type != "cuda"
        or any(t.device != q.device for t in (
            k_cache, page_table, visible_blocks, block_indices
        ))
        or q.dtype != k_cache.dtype or q.dtype not in (torch.bfloat16, torch.float16)
        or not all(isinstance(n, int) for n in (compress_ratio, token_topk, decode_query_len))
        or compress_ratio <= 0 or token_topk % compress_ratio != 0
        or not 1 <= token_topk // compress_ratio <= 512
        or not 1 <= decode_query_len <= 8
        or q.ndim != 3 or q.shape[0] % decode_query_len != 0
        or not 1 <= q.shape[1] <= 16 or not 16 <= q.shape[2] <= 256
        or k_cache.ndim != 4 or k_cache.shape[2:] != (1, q.shape[2])
        or k_cache.shape[0] < 1 or k_cache.shape[1] < 1
        or page_table.ndim != 2 or page_table.shape[0] < 1
        or q.shape[0] // decode_query_len != page_table.shape[0]
        or visible_blocks.shape != (q.shape[0],)
        or block_indices.shape != (q.shape[0], token_topk // compress_ratio)
        or block_indices.dtype != torch.int32 or visible_blocks.dtype != torch.int32
        or page_table.dtype not in (torch.int32, torch.int64)
        or any(t.stride(-1) != 1 for t in (q, k_cache, page_table, visible_blocks, block_indices))
        or torch.cuda.current_device() != q.device.index
    ):
        return False
    return _native_torch_topk_safe()


if vllm is not None:
    @triton.jit(do_not_specialize=["tiles_per_prog"])
    def _opt9_decode_score_tilemax_kernel(
        q_ptr, k_cache_ptr, page_table_ptr, visible_blocks_ptr, tile_max_ptr,
        stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
        stride_table_req, stride_tm_row, columns, num_tiles, tiles_per_prog,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        DQL: tl.constexpr, GROUP_G: tl.constexpr,
    ):
        NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
        Q_PAD: tl.constexpr = max(16 // NUM_HEADS_PADDED, triton.next_power_of_2(DQL))
        M_PAD: tl.constexpr = Q_PAD * NUM_HEADS_PADDED
        BLOCK_D: tl.constexpr = triton.next_power_of_2(HEAD_DIM)
        # 8 queries x 16 heads x D256 alone would occupy all 64 KiB.
        # Split only this corner, keeping whole queries and the same CTA grid.
        M: tl.constexpr = min(M_PAD, 16384 // BLOCK_D)
        R: tl.constexpr = M // NUM_HEADS_PADDED
        # Only CTA bases and physical page strides need wide addressing.
        req_i64 = tl.program_id(0).to(tl.int64)
        table = page_table_ptr + req_i64 * stride_table_req
        q_base = q_ptr + req_i64 * DQL * stride_q_row
        vis_base = visible_blocks_ptr + req_i64 * DQL
        tm_base = tile_max_ptr + req_i64 * DQL * stride_tm_row
        tile_start = tl.program_id(1) * tiles_per_prog
        dims = tl.arange(0, BLOCK_D)
        m = tl.arange(0, M)
        h_idx = m % NUM_HEADS_PADDED
        lanes = tl.arange(0, GROUP_G)

        for part in range(0, Q_PAD // R):
            d_idx = part * R + m // NUM_HEADS_PADDED
            q_tile = tl.load(
                q_base + d_idx[:, None] * stride_q_row + h_idx[:, None] * stride_q_head
                + dims[None, :],
                mask=(d_idx[:, None] < DQL) & (h_idx[:, None] < NUM_HEADS)
                & (dims[None, :] < HEAD_DIM), other=0.0,
            )
            q_ids = part * R + tl.arange(0, R)
            vis_vec = tl.load(vis_base + q_ids, mask=q_ids < DQL, other=0)
            vis_vec = tl.maximum(0, tl.minimum(vis_vec, columns))
            max_vis = tl.max(vis_vec, axis=0)
            for step in range(0, tiles_per_prog):
                tid = tile_start + step
                if tid < num_tiles:
                    dst = tm_base + q_ids * stride_tm_row + tid
                    if tid * GROUP_G < max_vis:
                        cols = tid * GROUP_G + lanes
                        tl.static_assert(cols.dtype == tl.int32)
                        live = cols < max_vis
                        phys_page = tl.load(
                            table + cols // PAGE_SIZE, mask=live, other=0,
                        ).to(tl.int64)
                        k_tile = tl.load(
                            k_cache_ptr + phys_page[None, :] * stride_cache_block
                            + (cols % PAGE_SIZE)[None, :] * stride_cache_token + dims[:, None],
                            mask=live[None, :] & (dims[:, None] < HEAD_DIM),
                            other=0.0,
                        )
                        dot = tl.dot(q_tile, k_tile, out_dtype=tl.float32)
                        dot = tl.where((h_idx[:, None] >= NUM_HEADS) | (dot < 0.0), 0.0, dot)
                        s = tl.sum(tl.reshape(dot, (R, NUM_HEADS_PADDED, GROUP_G)), axis=1)
                        s = tl.where(s != s, float("inf"), s)
                        s = tl.where(cols[None, :] < vis_vec[:, None], s, float("-inf"))
                        tl.store(dst, tl.max(s, axis=1), mask=q_ids < DQL)
                    else:
                        # Every row must be initialized, including on graph replay
                        # when the new batch may be shorter than the previous one.
                        tl.store(dst, float("-inf"), mask=q_ids < DQL)

    @triton.jit
    def _opt9_decode_rescore_kernel(
        q_ptr, k_cache_ptr, page_table_ptr, visible_blocks_ptr,
        win_tiles_ptr, cand_scores_ptr,
        stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
        stride_table_req, columns, block_topk,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        DQL: tl.constexpr, TILES_PER_CTA: tl.constexpr, GROUP_G: tl.constexpr,
    ):
        NUM_HEADS_PADDED: tl.constexpr = max(16, triton.next_power_of_2(NUM_HEADS))
        BLOCK_D: tl.constexpr = triton.next_power_of_2(HEAD_DIM)
        row = tl.program_id(0)
        row_i64 = row.to(tl.int64)
        first_tile = tl.program_id(1) * TILES_PER_CTA
        cand_base = cand_scores_ptr + row_i64 * block_topk * GROUP_G
        vis = tl.minimum(tl.load(visible_blocks_ptr + row_i64), columns)
        if vis <= block_topk:
            # Fine TopK still reads the whole row on every graph replay.
            offsets = first_tile * GROUP_G + tl.arange(0, TILES_PER_CTA * GROUP_G)
            tl.store(cand_base + offsets, float("-inf"), mask=offsets < block_topk * GROUP_G)
            return
        req_i64 = (row // DQL).to(tl.int64)
        table = page_table_ptr + req_i64 * stride_table_req
        q_base = q_ptr + row_i64 * stride_q_row
        win_base = win_tiles_ptr + row_i64 * block_topk
        dims = tl.arange(0, BLOCK_D)
        heads = tl.arange(0, NUM_HEADS_PADDED)
        q_tile = tl.load(
            q_base + heads[:, None] * stride_q_head + dims[None, :],
            mask=(heads[:, None] < NUM_HEADS) & (dims[None, :] < HEAD_DIM), other=0.0,
        )
        # Reuse Q across individual winning tiles. D128 needs just 8 KiB for Q+K.
        lanes = tl.arange(0, GROUP_G)
        for step in range(0, TILES_PER_CTA):
            ki = first_tile + step
            if ki < block_topk:
                tid = tl.load(win_base + ki)
                cols = tid * GROUP_G + lanes
                tl.static_assert(cols.dtype == tl.int32)
                live = cols < vis
                phys_page = tl.load(table + cols // PAGE_SIZE, mask=live, other=0).to(tl.int64)
                k_tile = tl.load(
                    k_cache_ptr + phys_page[None, :] * stride_cache_block
                    + (cols % PAGE_SIZE)[None, :] * stride_cache_token + dims[:, None],
                    mask=live[None, :] & (dims[:, None] < HEAD_DIM), other=0.0,
                )
                dot = tl.dot(q_tile, k_tile, out_dtype=tl.float32)
                dot = tl.where((heads[:, None] >= NUM_HEADS) | (dot < 0.0), 0.0, dot)
                score = tl.sum(dot, axis=0)
                score = tl.where(score != score, float("inf"), score)
                score = tl.where(live, score, float("-inf"))
                tl.store(cand_base + ki * GROUP_G + lanes, score)

    @triton.jit
    def _opt9_decode_finalize_indices_kernel(
        win_tiles_ptr, local_idx_ptr, visible_blocks_ptr, block_indices_ptr,
        stride_out, columns, block_topk, BLOCK_TOPK: tl.constexpr,
    ):
        row_i64 = tl.program_id(0).to(tl.int64)
        vis = tl.maximum(0, tl.minimum(tl.load(visible_blocks_ptr + row_i64), columns))
        r = tl.arange(0, BLOCK_TOPK)
        m = r < block_topk
        dst = block_indices_ptr + row_i64 * stride_out + r
        if vis <= block_topk:
            tl.store(dst, tl.where(r < vis, r, -1), mask=m)
            return
        lidx = tl.load(local_idx_ptr + row_i64 * block_topk + r, mask=m, other=0).to(tl.int32)
        wt = tl.load(win_tiles_ptr + row_i64 * block_topk + (lidx >> 4), mask=m, other=0)
        tl.store(dst, (wt << 4) | (lidx & 15), mask=m)


def _opt9_use_tilemax(mode, columns, block_topk, min_cols):
    return (block_topk * _OPT7_GROUP_G < columns <= _OPT7_MAX_SUPPORTED_COLS
            and (mode == "v2" or (mode == "auto" and columns > min_cols)))


def _opt9_geometry(page_size, heads, dim, dql):
    return dict(PAGE_SIZE=page_size, NUM_HEADS=heads, HEAD_DIM=dim,
                DQL=dql, GROUP_G=_OPT7_GROUP_G, num_stages=_STAGES)


def _opt9_qsa_select_paged_decode(
    q, k_cache, page_table, visible_blocks, token_topk,
    compress_ratio, decode_query_len, block_indices,
):
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    args = (q, k_cache, page_table, visible_blocks, token_topk,
            compress_ratio, decode_query_len, block_indices)
    mode = _opt9_setting()
    if mode == "off" or not _opt9_eligible(*args):
        return qsa_indexer._fl_qsa_original_select_paged_decode(*args)

    columns = page_table.shape[1] * k_cache.shape[1]
    block_topk = token_topk // compress_ratio
    min_cols, tiles_per_cta, warps = _opt9_config()
    if not _opt9_use_tilemax(mode, columns, block_topk, min_cols):
        return qsa_indexer._fl_qsa_original_select_paged_decode(*args)

    import torch

    rows, heads, dim = q.shape
    requests = page_table.shape[0]
    num_tiles = triton.cdiv(columns, _OPT7_GROUP_G)
    tpp = _opt9_tiles_per_prog(requests, num_tiles)
    config = (mode, min_cols, tiles_per_cta, warps)
    if config not in _OPT9_LOGGED and not torch.cuda.is_current_stream_capturing():
        _OPT9_LOGGED.add(config)
        logger.info(
            "MetaX QSA Opt9 active mode=%s min_cols=%d rescore_tiles_per_cta=%d "
            "rescore_warps=%d columns=%d requests=%d dql=%d tiles_per_prog=%d",
            *config, columns, requests, decode_query_len, tpp,
        )

    # Both score buffers are shape-static in capture. No full logits or
    # candidate-column matrix is needed, even for mixed-length requests.
    tile_max = q.new_empty((rows, num_tiles), dtype=torch.float32)
    cand_scores = q.new_empty((rows, block_topk * _OPT7_GROUP_G), dtype=torch.float32)
    strides = (*q.stride()[:2], *k_cache.stride()[:2], page_table.stride(0))
    geometry = _opt9_geometry(k_cache.shape[1], heads, dim, decode_query_len)
    _opt9_decode_score_tilemax_kernel[(requests, triton.cdiv(num_tiles, tpp))](
        q, k_cache, page_table, visible_blocks, tile_max,
        *strides, num_tiles, columns, num_tiles, tpp, num_warps=2, **geometry,
    )
    win_tiles = torch.topk(
        tile_max, block_topk, dim=-1, largest=True, sorted=False
    ).indices.to(torch.int32)
    _opt9_decode_rescore_kernel[(rows, triton.cdiv(block_topk, tiles_per_cta))](
        q, k_cache, page_table, visible_blocks, win_tiles, cand_scores,
        *strides, columns, block_topk, TILES_PER_CTA=tiles_per_cta, num_warps=warps,
        **geometry,
    )
    local_idx = torch.topk(
        cand_scores, block_topk, dim=-1, largest=True, sorted=False
    ).indices
    _opt9_decode_finalize_indices_kernel[(rows,)](
        win_tiles, local_idx, visible_blocks, block_indices,
        block_indices.stride(0), columns, block_topk,
        BLOCK_TOPK=triton.next_power_of_2(block_topk), num_warps=4, num_stages=_STAGES,
    )


def _opt9_warmup_qsa_mqa_paged_decode(
    k_cache, page_table, *, num_heads, head_dim, max_decode_query_len,
    max_num_reqs, max_num_batched_tokens,
):
    """Keep upstream rollback profiles and compile Opt9 without launching it."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    profiles = qsa_indexer._fl_qsa_original_warmup_qsa_mqa_paged_decode(
        k_cache, page_table, num_heads=num_heads, head_dim=head_dim,
        max_decode_query_len=max_decode_query_len, max_num_reqs=max_num_reqs,
        max_num_batched_tokens=max_num_batched_tokens,
    )
    mode = _opt9_setting()
    if mode == "off" or not _native_torch_topk_safe():
        return profiles

    import torch

    max_dql = min(max_decode_query_len, 8)
    if (k_cache.dtype not in (torch.bfloat16, torch.float16)
            or not 1 <= num_heads <= 16 or not 16 <= head_dim <= 256
            or k_cache.ndim != 4 or k_cache.shape[1] < 1 or page_table.ndim != 2
            or max_dql < 1 or max_num_reqs < 1 or max_num_batched_tokens < 1):
        return profiles
    page_size = k_cache.shape[1]
    columns = page_table.shape[1] * page_size
    block_topk = 512
    min_cols, tiles_per_cta, warps = _opt9_config()
    if not _opt9_use_tilemax(mode, columns, block_topk, min_cols):
        return profiles

    # The batch dimension affects grids only. One representative request
    # covers every runtime tiles_per_prog value for this DQL and layout.
    tensor = qsa_indexer.TritonWarmupTensor
    cache = tensor(k_cache.dtype, shape=tuple(k_cache.shape))
    table = tensor(page_table.dtype, shape=(max_num_reqs, page_table.shape[1]))
    strides = (num_heads * head_dim, head_dim, k_cache.stride(0),
               k_cache.stride(1), page_table.stride(0))
    num_tiles = triton.cdiv(columns, _OPT7_GROUP_G)
    tpp = _opt9_tiles_per_prog(1, num_tiles)
    for dql in range(1, max_dql + 1):
        q = tensor(k_cache.dtype, shape=(dql, num_heads, head_dim))
        visible = tensor(torch.int32, shape=(dql,))
        tile_max = tensor(torch.float32, shape=(dql, num_tiles))
        wins = tensor(torch.int32, shape=(dql, block_topk))
        candidates = tensor(torch.float32, shape=(dql, block_topk * _OPT7_GROUP_G))
        local_idx = tensor(torch.int64, shape=(dql, block_topk))
        out = tensor(torch.int32, shape=(dql, block_topk))
        geometry = _opt9_geometry(page_size, num_heads, head_dim, dql)
        _opt9_decode_score_tilemax_kernel.warmup(
            q, cache, table, visible, tile_max,
            *strides, num_tiles, columns, num_tiles, tpp, num_warps=2, **geometry,
            grid=(1, triton.cdiv(num_tiles, tpp)),
        )
        _opt9_decode_rescore_kernel.warmup(
            q, cache, table, visible, wins, candidates,
            *strides, columns, block_topk, TILES_PER_CTA=tiles_per_cta, num_warps=warps,
            **geometry, grid=(dql, triton.cdiv(block_topk, tiles_per_cta)),
        )
        _opt9_decode_finalize_indices_kernel.warmup(
            wins, local_idx, visible, out, block_topk, columns, block_topk,
            BLOCK_TOPK=triton.next_power_of_2(block_topk), num_warps=4, num_stages=_STAGES,
            grid=(dql,),
        )

    key = (max_dql, columns, num_heads, head_dim, tiles_per_cta, warps)
    if key not in _OPT9_WARMUP_LOGGED:
        _OPT9_WARMUP_LOGGED.add(key)
        logger.info(
            "MetaX QSA Opt9 warmup compiled dql=1..%d columns=%d heads=%d dim=%d "
            "rescore_tiles_per_cta=%d rescore_warps=%d", *key,
        )
    return profiles


def _install_opt9(qsa_indexer):
    if not hasattr(qsa_indexer, "qsa_select_paged_decode"):
        return
    if not hasattr(qsa_indexer, "_fl_qsa_original_select_paged_decode"):
        qsa_indexer._fl_qsa_original_select_paged_decode = qsa_indexer.qsa_select_paged_decode
    qsa_indexer.qsa_select_paged_decode = _opt9_qsa_select_paged_decode
    if not hasattr(qsa_indexer, "warmup_qsa_mqa_paged_decode"):
        return
    if not hasattr(qsa_indexer, "_fl_qsa_original_warmup_qsa_mqa_paged_decode"):
        qsa_indexer._fl_qsa_original_warmup_qsa_mqa_paged_decode = (
            qsa_indexer.warmup_qsa_mqa_paged_decode
        )
    original = qsa_indexer._fl_qsa_original_warmup_qsa_mqa_paged_decode
    qsa_indexer.warmup_qsa_mqa_paged_decode = _opt9_warmup_qsa_mqa_paged_decode

    # The model's JIT registry may have imported the function by value.
    import sys

    for name, module in tuple(sys.modules.items()):
        if "qwen4_exp" not in name or module is None:
            continue
        # Check existing bindings only, without triggering lazy module imports.
        namespace = vars(module)
        if namespace.get("warmup_qsa_mqa_paged_decode") is original:
            namespace["warmup_qsa_mqa_paged_decode"] = _opt9_warmup_qsa_mqa_paged_decode


def _opt8_setting():
    return _qsa_env(_OPT8_PREFIX, "off", ("off", "probe", "auto", "force"))


def _opt8_config():
    return (
        _qsa_env(_OPT8_PREFIX + "_MIN_ROWS", 512, minimum=2),
        _qsa_env(_OPT8_PREFIX + "_MAX_BLOCKS", 768, range(512, 1025)),
        _qsa_env(_OPT8_PREFIX + "_WARPS", 4, (2, 4)),
    )


def _opt8_eligible(
    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
    use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate,
):
    import torch

    if (
        use_prefill_config is not True or q.device.type != "cuda"
        or q.dtype != torch.bfloat16 or q.ndim != 3 or q.shape[1:] != (8, 256)
        or q.shape[0] < 2 or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype
        or k_cache.ndim != 4 or k_cache.shape[2:] != (1, 256)
        or v_cache.shape != k_cache.shape
        or (v_cache.stride(0), v_cache.stride(1)) != (k_cache.stride(0), k_cache.stride(1))
        or k_cache.shape[0] < 1
        or k_cache.shape[1] < 4 or k_cache.shape[1] % 4 != 0
        or logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]
        or not 0 <= logical_indices.shape[1] - 1 <= 2052
        or block_table.ndim != 2 or min(block_table.shape) < 1
        or token_to_req.shape != (q.shape[0],)
        or any(t.dtype != torch.int32 for t in (logical_indices, block_table, token_to_req))
        or any(t.device != q.device or t.stride(-1) != 1 for t in (
            q, k_cache, v_cache, logical_indices, block_table, token_to_req
        ))
        or output_gate is None or output_gate.device != q.device
        or not output_gate.is_contiguous() or output_gate.numel() != q.numel()
        or output_gate.dtype not in (torch.bfloat16, torch.float32)
        or (out is not None and (out.device != q.device or out.shape != q.shape
                                 or out.dtype != q.dtype or out.stride(-1) != 1))
        or torch.cuda.current_device() != q.device.index
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    # The verified bridge binds its producer inside expand_qsa_block_indices.
    # Let the original _PadBlockMKernel consume the one-shot provenance.
    bridge = _paired_prefix
    if bridge is None:
        # A module loaded by path can inherit an already-tuned owner whose
        # split-K wrapper belongs to the first import of this patch.
        import sys

        bridge = sys.modules.get(f"{__package__}.qsa_paired_prefix_bridge")
    frame = getattr(bridge, "_frame", None)
    return frame is None or not getattr(frame.get(), "fresh", False)


if vllm is not None:
    @triton.jit
    def _opt8_build_pair_union_kernel(
        indices, requests, u_toks, u_masks, u_tok_cnt, u_blk_cnt, stride_idx, num_requests,
        SEL_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr,
        PAGE_TABLE_WIDTH: tl.constexpr, MAX_BLOCKS: tl.constexpr,
        MAX_TOKS: tl.constexpr, STORE_TOKENS: tl.constexpr,
    ):
        gid = tl.program_id(0).to(tl.int64)
        q0 = gid * 2
        q1 = q0 + 1
        req0 = tl.load(requests + q0)
        req1 = tl.load(requests + q1)
        if (req0 != req1) | (req0 < 0) | (req0 >= num_requests):
            tl.store(u_tok_cnt + gid, -1)
            tl.store(u_blk_cnt + gid, -1)
            return

        row0 = indices + q0 * stride_idx
        row1 = indices + q1 * stride_idx
        raw0 = tl.load(row0 + SEL_WIDTH)
        raw1 = tl.load(row1 + SEL_WIDTH)
        vc0 = tl.maximum(0, tl.minimum(raw0, SEL_WIDTH))
        vc1 = tl.maximum(0, tl.minimum(raw1, SEL_WIDTH))
        nq0 = tl.minimum(vc0 // 4, 512)
        nq1 = tl.minimum(vc1 // 4, 512)
        rem0 = vc0 - nq0 * 4
        rem1 = vc1 - nq1 * 4
        if (raw0 > 2052) | (raw1 > 2052) | (rem0 > 4) | (rem1 > 4):
            tl.store(u_tok_cnt + gid, -1)
            tl.store(u_blk_cnt + gid, -1)
            return

        i = tl.arange(0, 1024)
        bit = i >> 9
        rank = i & 511
        active = rank < tl.where(bit == 0, nq0, nq1)
        src = row0 + bit.to(tl.int64) * stride_idx + rank * 4
        t0 = tl.load(src, mask=active, other=0)
        t1 = tl.load(src + 1, mask=active, other=0)
        t2 = tl.load(src + 2, mask=active, other=0)
        t3 = tl.load(src + 3, mask=active, other=0)
        aligned = ((t0 >= 0) & ((t0 & 3) == 0) & (t1 == t0 + 1)
                   & (t2 == t0 + 2) & (t3 == t0 + 3)
                   & (t0 // PAGE_SIZE < PAGE_TABLE_WIDTH))
        if tl.sum((active & ~aligned).to(tl.int32), axis=0) != 0:
            tl.store(u_tok_cnt + gid, -1)
            tl.store(u_blk_cnt + gid, -1)
            return

        # A valid block has at most one key of each parity. Never silently
        # drop a duplicate within one row: that would change its softmax.
        keys = tl.where(active, ((t0 >> 2) << 1) | bit, 0x7FFFFFFE | bit)
        keys = tl.sort(keys)
        valid = keys < 0x7FFFFFFE
        prev = tl.gather(keys, tl.maximum(i - 1, 0), axis=0)
        duplicate = valid & (i > 0) & (keys == prev)
        blk = keys >> 1
        first = valid & ((i == 0) | (blk != (prev >> 1)))
        count = tl.sum(first.to(tl.int32), axis=0)
        if (count > MAX_BLOCKS) | (tl.sum(duplicate.to(tl.int32), axis=0) != 0):
            tl.store(u_tok_cnt + gid, -1)
            tl.store(u_blk_cnt + gid, -1)
            return

        # Validate the entire flat stream before the paired kernel uses it.
        j = tl.arange(0, 8)
        tail_live = j < rem0 + rem1
        second = j >= rem0
        offset = tl.where(second, nq1 * 4 + j - rem0, nq0 * 4 + j)
        tail = tl.load(
            row0 + second.to(tl.int64) * stride_idx + offset,
            mask=tail_live, other=0,
        )
        bad_tail = tail_live & ((tail < 0) | (tail // PAGE_SIZE >= PAGE_TABLE_WIDTH))
        if tl.sum(bad_tail.to(tl.int32), axis=0) != 0:
            tl.store(u_tok_cnt + gid, -1)
            tl.store(u_blk_cnt + gid, -1)
            return

        if STORE_TOKENS:
            nxt = tl.gather(keys, tl.minimum(i + 1, 1023), axis=0)
            both = (i < 1023) & (blk == (nxt >> 1))
            membership = tl.where(both, 3, (keys & 1) + 1)
            base = gid * MAX_TOKS + (tl.cumsum(first.to(tl.int32), axis=0) - 1) * 4
            for c in tl.static_range(0, 4):
                tl.store(u_toks + base + c, blk * 4 + c, mask=first)
                tl.store(u_masks + base + c, membership, mask=first)
            # Preserve tail multiplicity and per-query membership.
            dst = gid * MAX_TOKS + count * 4 + j
            tl.store(u_toks + dst, tail, mask=tail_live)
            tl.store(u_masks + dst, tl.where(second, 2, 1), mask=tail_live)
        tl.store(u_tok_cnt + gid, count * 4 + rem0 + rem1)
        tl.store(u_blk_cnt + gid, count)

    @triton.jit
    def _opt8_attention_step(
        query, k_cache_ptr, v_cache_ptr, phys, page_off, membership, row_bit,
        stride_kv_block, stride_kv_token,
        score_scale, max_value, normalizer, accumulator, HEAD_DIM: tl.constexpr,
    ):
        dims = tl.arange(0, HEAD_DIM)
        live = membership != 0
        kv_off = phys * stride_kv_block + page_off * stride_kv_token
        keys = tl.load(
            k_cache_ptr + kv_off[None, :] + dims[:, None],
            mask=live[None, :], other=0.0,
        )
        # Issue V before QK so its memory latency can overlap the dot and softmax.
        values = tl.load(
            v_cache_ptr + kv_off[:, None] + dims[None, :],
            mask=live[:, None], other=0.0,
        )
        scores = tl.dot(query, keys) * score_scale
        valid = (row_bit[:, None] & membership[None, :]) != 0
        scores = tl.where(valid, scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(valid, tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None],
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        return next_max, normalizer, accumulator

    @triton.jit
    def _opt8_store_output(
        out_base, gate_base, rows_rel, heads, active, stride_o_row, stride_o_head,
        accumulator, normalizer, HEAD_DIM: tl.constexpr,
    ):
        dims = tl.arange(0, HEAD_DIM)
        inv = 1.0 / tl.maximum(normalizer, 1.0e-20)
        result = tl.where(normalizer[:, None] > 0, accumulator * inv[:, None], 0.0)
        # The owner rounds the attention result once *before* gating.
        result = result.to(tl.bfloat16)
        gate = tl.load(
            gate_base + (rows_rel[:, None] * 8 + heads[:, None]) * HEAD_DIM + dims[None, :],
            mask=active[:, None], other=0.0,
        ).to(tl.float32)
        result = result.to(tl.float32) * tl.sigmoid(gate)
        tl.store(
            out_base + rows_rel[:, None] * stride_o_row + heads[:, None] * stride_o_head
            + dims[None, :], result, mask=active[:, None],
        )

    @triton.jit
    def _opt8_token_pages(
        table, tokens, live, num_pages, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
    ):
        tl.static_assert(tokens.dtype == tl.int32)
        logical = tokens // PAGE_SIZE
        valid = live & (tokens >= 0) & (logical < PAGE_TABLE_WIDTH)
        phys_i32 = tl.load(table + logical, mask=valid, other=-1)
        valid = valid & (phys_i32 >= 0) & (phys_i32 < num_pages)
        return tl.where(valid, phys_i32, 0).to(tl.int64), tokens % PAGE_SIZE, valid

    @triton.jit
    def _opt8_union2_gqa_kernel(
        u_toks, u_masks, u_tok_cnt,
        q_ptr, k_cache_ptr, v_cache_ptr, table_ptr, requests, out_ptr, gate_ptr,
        stride_q_row, stride_q_head, stride_kv_block, stride_kv_token,
        stride_table, stride_o_row, stride_o_head,
        num_pages, softmax_scale,
        MAX_TOKS: tl.constexpr, PAGE_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        gid = tl.program_id(0)
        n_tok = tl.load(u_tok_cnt + gid)
        if n_tok < 0:
            return
        gid_i64 = gid.to(tl.int64)
        req = tl.load(requests + gid_i64 * 2)
        table = table_ptr + req.to(tl.int64) * stride_table
        q_base = q_ptr + gid_i64 * 2 * stride_q_row
        m = tl.arange(0, 16)
        row_bit = tl.where(m < 8, 1, 2)
        dims = tl.arange(0, HEAD_DIM)
        query = tl.load(
            q_base + (m // 8)[:, None] * stride_q_row + (m % 8)[:, None] * stride_q_head
            + dims[None, :],
        )
        max_value = tl.full((16,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((16,), dtype=tl.float32)
        accumulator = tl.zeros((16, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634

        u_toks_base = u_toks + gid_i64 * MAX_TOKS
        u_masks_base = u_masks + gid_i64 * MAX_TOKS
        lanes = tl.arange(0, BLOCK_N)
        for tile in range(0, tl.cdiv(n_tok, BLOCK_N)):
            cols = tile * BLOCK_N + lanes
            in_range = cols < n_tok
            tok = tl.load(u_toks_base + cols, mask=in_range, other=0)
            umask = tl.load(u_masks_base + cols, mask=in_range, other=0)
            tl.static_assert(tok.dtype == tl.int32)
            phys_i32 = tl.load(table + tok // PAGE_SIZE, mask=in_range, other=-1)
            valid_p = (phys_i32 >= 0) & (phys_i32 < num_pages)
            phys = tl.where(valid_p, phys_i32, 0).to(tl.int64)
            page_off = tok % PAGE_SIZE
            membership = tl.where(valid_p, umask, 0)
            max_value, normalizer, accumulator = _opt8_attention_step(
                query, k_cache_ptr, v_cache_ptr, phys, page_off, membership, row_bit,
                stride_kv_block, stride_kv_token,
                score_scale, max_value, normalizer, accumulator, HEAD_DIM,
            )
        gid_out = tl.program_id(0).to(tl.int64)
        m_out = tl.arange(0, 16)
        out_base = out_ptr + gid_out * 2 * stride_o_row
        gate_base = gate_ptr + gid_out * 2 * 8 * HEAD_DIM
        _opt8_store_output(
            out_base, gate_base, m_out // 8, m_out % 8, m_out < 16,
            stride_o_row, stride_o_head, accumulator, normalizer, HEAD_DIM,
        )

    @triton.jit
    def _opt8_fallback_single_gqa_kernel(
        indices, u_tok_cnt, stride_idx, num_pairs, num_requests,
        q_ptr, k_cache_ptr, v_cache_ptr, table_ptr, requests, out_ptr, gate_ptr,
        stride_q_row, stride_q_head, stride_kv_block, stride_kv_token,
        stride_table, stride_o_row, stride_o_head,
        num_pages, softmax_scale,
        SEL_WIDTH: tl.constexpr, PAGE_SIZE: tl.constexpr, PAGE_TABLE_WIDTH: tl.constexpr,
        BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
    ):
        row = tl.program_id(0)
        # Odd final rows have no entry in u_tok_cnt. Mask the load itself.
        count = tl.load(u_tok_cnt + row // 2, mask=row < num_pairs * 2, other=-1)
        if count >= 0:
            return
        row_i64 = row.to(tl.int64)
        req = tl.load(requests + row_i64)
        table = table_ptr + req.to(tl.int64) * stride_table
        src = indices + row_i64 * stride_idx
        vc = tl.maximum(0, tl.minimum(tl.load(src + SEL_WIDTH), SEL_WIDTH))
        vc = tl.where((req >= 0) & (req < num_requests), vc, 0)
        q_base = q_ptr + row_i64 * stride_q_row
        heads = tl.arange(0, 16)
        dims = tl.arange(0, HEAD_DIM)
        query = tl.load(
            q_base + heads[:, None] * stride_q_head + dims[None, :],
            mask=heads[:, None] < 8, other=0.0,
        )
        max_value = tl.full((16,), -1.0e20, dtype=tl.float32)
        normalizer = tl.zeros((16,), dtype=tl.float32)
        accumulator = tl.zeros((16, HEAD_DIM), dtype=tl.float32)
        score_scale = softmax_scale * 1.4426950408889634
        row_bit = tl.full((16,), 1, dtype=tl.int32)
        for tile in range(0, tl.cdiv(vc, BLOCK_N)):
            cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
            tokens = tl.load(src + cols, mask=cols < vc, other=0)
            phys, page_off, valid = _opt8_token_pages(
                table, tokens, cols < vc, num_pages, PAGE_SIZE, PAGE_TABLE_WIDTH,
            )
            max_value, normalizer, accumulator = _opt8_attention_step(
                query, k_cache_ptr, v_cache_ptr, phys, page_off, valid.to(tl.int32), row_bit,
                stride_kv_block, stride_kv_token,
                score_scale, max_value, normalizer, accumulator, HEAD_DIM,
            )
        row_out = tl.program_id(0).to(tl.int64)
        heads_out = tl.arange(0, 16)
        out_base = out_ptr + row_out * stride_o_row
        gate_base = gate_ptr + row_out * 8 * HEAD_DIM
        rows_rel = tl.zeros((16,), dtype=tl.int32)
        _opt8_store_output(
            out_base, gate_base, rows_rel, heads_out, heads_out < 8,
            stride_o_row, stride_o_head, accumulator, normalizer, HEAD_DIM,
        )


def _opt8_build_pairs(logical_indices, token_to_req, block_table, page_size, max_blocks,
                      store_tokens=True):
    pairs = logical_indices.shape[0] // 2
    max_toks = max_blocks * 4 + 8
    # Counts-only probe compiles out expansion and needs no token buffers.
    u_toks = logical_indices.new_empty((pairs, max_toks)) if store_tokens else None
    u_masks = logical_indices.new_empty((pairs, max_toks)) if store_tokens else None
    u_tok_cnt = logical_indices.new_empty((pairs,))
    u_blk_cnt = logical_indices.new_empty((pairs,))
    _opt8_build_pair_union_kernel[(pairs,)](
        logical_indices, token_to_req, u_toks, u_masks, u_tok_cnt, u_blk_cnt,
        logical_indices.stride(0), block_table.shape[0],
        SEL_WIDTH=logical_indices.shape[1] - 1, PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1], MAX_BLOCKS=max_blocks,
        MAX_TOKS=max_toks, STORE_TOKENS=store_tokens, num_warps=4, num_stages=_STAGES,
    )
    return u_toks, u_masks, u_tok_cnt, u_blk_cnt


def _opt8_probe(logical_indices, union_cnt, max_blocks):
    # Diagnostic only: a single compact host transfer. Use the full 1024
    # capacity at merge time to avoid censoring low-overlap pairs.
    import torch

    pairs = union_cnt.shape[0]
    counts = logical_indices[:2 * pairs, -1].reshape(pairs, 2)
    sample = torch.cat((counts, union_cnt[:, None]), dim=1).tolist()
    overlap = []
    sizes = []
    fallback = 0
    for left, right, size in sample:
        fallback += size < 0 or size > max_blocks
        if size < 0:
            continue
        sizes.append(size)
        a, b = (min(512, max(0, min(c, logical_indices.shape[1] - 1)) // 4)
                for c in (left, right))
        if max(a, b):
            overlap.append(100.0 * (a + b - size) / max(a, b))
    overlap.sort()
    logger.info(
        "MetaX QSA Opt8 probe call=%d pairs=%d valid=%d overlap_samples=%d "
        "overlap_mean=%.2f%% p50=%.2f%% p90=%.2f%% mean_union_blocks=%.2f "
        "fallback=%.2f%% max_blocks=%d",
        _OPT8_PROBE_CALLS, pairs, len(sizes), len(overlap),
        sum(overlap) / len(overlap) if overlap else float("nan"),
        overlap[(len(overlap) - 1) // 2] if overlap else float("nan"),
        overlap[(9 * len(overlap) - 1) // 10] if overlap else float("nan"),
        sum(sizes) / len(sizes) if sizes else float("nan"),
        100.0 * fallback / pairs, max_blocks,
    )


def _opt8_qsa_sparse_paged_attention(
    q, k_cache, v_cache, logical_indices, block_table, token_to_req,
    use_prefill_config, out=None, k_scale=None, v_scale=None, *, output_gate,
):
    global _OPT8_PROBE_CALLS
    from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_attn

    original = qsa_attn._fl_qsa_original_sparse_paged_attention
    args = (q, k_cache, v_cache, logical_indices, block_table, token_to_req,
            use_prefill_config, out, k_scale, v_scale)
    mode = _opt8_setting()
    if (mode == "off" or (mode == "probe" and _OPT8_PROBE_CALLS >= _OPT8_PROBE_LIMIT)
            or not _opt8_eligible(*args, output_gate=output_gate)):
        return original(*args, output_gate=output_gate)

    min_rows, max_blocks, warps = _opt8_config()
    rows = q.shape[0]
    if mode in ("auto", "probe") and rows < min_rows:
        return original(*args, output_gate=output_gate)
    page_size = k_cache.shape[1]
    if mode == "probe":
        result = original(*args, output_gate=output_gate)
        _OPT8_PROBE_CALLS += 1
        try:
            _, _, _, u_blk_cnt = _opt8_build_pairs(
                logical_indices, token_to_req, block_table, page_size, 1024, store_tokens=False,
            )
            _opt8_probe(logical_indices, u_blk_cnt, max_blocks)
        except Exception:
            # A failed diagnostic must not retry or replace the original call.
            _OPT8_PROBE_CALLS = _OPT8_PROBE_LIMIT
            logger.exception("MetaX QSA Opt8 probe disabled after sampling failure")
        return result

    import torch

    if out is None:
        out = torch.empty_like(q)
    pairs = rows // 2
    u_toks, u_masks, u_tok_cnt, _ = _opt8_build_pairs(
        logical_indices, token_to_req, block_table, page_size, max_blocks,
    )
    common = (
        q, k_cache, v_cache, block_table, token_to_req, out, output_gate,
        *q.stride()[:2], *k_cache.stride()[:2],
        block_table.stride(0), *out.stride()[:2], k_cache.shape[0], q.shape[2] ** -0.5,
    )
    geometry = dict(PAGE_SIZE=page_size, BLOCK_N=16, HEAD_DIM=256, num_stages=_STAGES)
    _opt8_union2_gqa_kernel[(pairs,)](
        u_toks, u_masks, u_tok_cnt, *common, MAX_TOKS=max_blocks * 4 + 8, num_warps=warps, **geometry,
    )
    # No host predicate, compaction of fallback rows or dynamic allocation.
    _opt8_fallback_single_gqa_kernel[(rows,)](
        logical_indices, u_tok_cnt, logical_indices.stride(0), pairs, block_table.shape[0],
        *common, SEL_WIDTH=logical_indices.shape[1] - 1, PAGE_TABLE_WIDTH=block_table.shape[1],
        num_warps=2, **geometry,
    )
    return out


def _install_opt8(qsa_attn):
    if not hasattr(qsa_attn, "qsa_sparse_paged_attention"):
        return
    if not hasattr(qsa_attn, "_fl_qsa_original_sparse_paged_attention"):
        qsa_attn._fl_qsa_original_sparse_paged_attention = qsa_attn.qsa_sparse_paged_attention
    qsa_attn.qsa_sparse_paged_attention = _opt8_qsa_sparse_paged_attention


def apply() -> bool:
    global _paired_prefix, _paired_prefix_64
    from vllm.platforms import current_platform

    if not (current_platform.is_cuda_alike() and not current_platform.is_cuda()):
        return False
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_attn
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer
    except Exception:  # Qwen4Exp absent in this vLLM build
        return False
    from . import qsa_deterministic_topk_bridge

    verified_dense_short_path = qsa_deterministic_topk_bridge.install(qsa_indexer)
    if getattr(qsa_indexer, "_metax_qsa_tuned", False):
        _install_opt7(qsa_indexer)
        _install_opt9(qsa_indexer)
        _install_opt8(qsa_attn)
        return True

    qsa_indexer._fl_qsa_original_prefill_logits = qsa_indexer._prefill_logits
    qsa_indexer._prefill_logits = _metax_prefill_logits
    qsa_indexer._qsa_mqa_paged_uniform_kernel = _StagesOneKernel(
        qsa_indexer._qsa_mqa_paged_uniform_kernel
    )
    _pad_uniform_kernel_heads(qsa_indexer)
    c550_profiles = _supports_c550_profiles(current_platform, qsa_attn)
    if c550_profiles:
        qsa_attn._select_config = _qsa_c550_profile_selector(
            qsa_attn._select_config, True, True
        )
        logger.info(
            "MetaX C550 QSA defaults: decode M64 BN16, prefill-path M8192 warps2"
        )
    qsa_attn._qsa_sparse_paged_gqa_splitk_kernel = _PadBlockMKernel(
        qsa_attn._qsa_sparse_paged_gqa_splitk_kernel, c550_profiles, c550_profiles
    )
    qsa_indexer._metax_qsa_tuned = True
    if c550_profiles:
        from . import qsa_paired_prefix_bridge

        if qsa_paired_prefix_bridge.install(qsa_indexer):
            _paired_prefix = qsa_paired_prefix_bridge
            _paired_prefix_64 = verified_dense_short_path
    _install_opt7(qsa_indexer)
    _install_opt9(qsa_indexer)
    _install_opt8(qsa_attn)
    logger.info(
        "MetaX QSA tuning: prefill TILE_R=%d STAGES=%d; indexer NUM_HEADS_PADDED>=16, "
        "STAGES=%d; splitk BLOCK_M>=16 STAGES=%d (launch+warmup); "
        "splitk prefill BLOCK_N=%d num_warps=%s (NUM_SPLITS==1, %s, default %d; "
        "%s, default %d = untouched); base decode BLOCK_N<=32",
        _TILE_R,
        _STAGES,
        _STAGES,
        _STAGES,
        _prefill_block_n(),
        _prefill_warps() or "table",
        _PREFILL_BN_ENV,
        _PREFILL_BN_DEFAULT,
        _PREFILL_WARPS_ENV,
        _PREFILL_WARPS_DEFAULT,
    )
    return True


if vllm is not None:
    apply()
