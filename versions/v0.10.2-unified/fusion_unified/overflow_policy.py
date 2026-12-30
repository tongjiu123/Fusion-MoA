"""Request-local overflow admission and protocol-safe public diagnostics."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Mapping, MutableMapping, Sequence, get_args

OverflowMode = Literal["off", "auto", "mapreduce", "rlm", "hybrid"]
PoolTier = Literal["green", "yellow", "red"]
_MODES = get_args(OverflowMode)
_TIERS = get_args(PoolTier)


@dataclass(frozen=True)
class DeploymentOverflowConfig:
    enabled: bool = False
    default_mode: OverflowMode = "auto"
    switch_file: str | None = None
    native_context_limit: int = 1_048_576
    target_subcall_tokens: int = 850_000
    hard_max_virtual_tokens: int = 16_000_000
    max_concurrent_green: int = 4
    max_concurrent_yellow: int = 2
    default_deadline_seconds: float = 300.0
    shed_on_red_tier: bool = True


@dataclass(frozen=True)
class TenantOverflowPolicy:
    allow_overflow: bool = True
    default_opt_in: bool = True
    max_virtual_tokens: int = 8_000_000
    max_deadline_seconds: float = 300.0
    allowed_modes: tuple[OverflowMode, ...] = ("auto", "mapreduce", "rlm", "hybrid")
    allow_moa_advisors: bool = True


@dataclass(frozen=True)
class RequestOverflowDirective:
    requested_enabled: bool | None = None
    requested_mode: OverflowMode | None = None
    requested_deadline_seconds: float | None = None
    allow_moa_advisors: bool | None = None


@dataclass(frozen=True)
class OverflowDecision:
    admitted: bool
    mode: OverflowMode
    effective_deadline_seconds: float
    effective_max_fanout: int
    allow_moa_advisors: bool
    pool_tier: PoolTier
    reject_code: str = ""


def _mode(value: Any) -> OverflowMode:
    normalized = value.strip().lower() if isinstance(value, str) else ""
    return normalized if normalized in _MODES else "off"


def _seconds(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isinstance(value, bool) and math.isfinite(seconds) and seconds > 0:
        return seconds
    return None


def parse_request_directive(
    headers: Mapping[str, Any], body: MutableMapping[str, Any]
) -> RequestOverflowDirective:
    """Consume metadata.fusion in-place without modifying shared nested mappings."""
    metadata = body.get("metadata")
    fusion = {}
    if isinstance(metadata, Mapping) and "fusion" in metadata:
        cleaned = dict(metadata)
        fusion = cleaned.pop("fusion")
        if cleaned:
            body["metadata"] = cleaned
        else:
            del body["metadata"]
        if not isinstance(fusion, Mapping):
            fusion = {"overflow_context": False}

    lower = {key.lower(): value for key, value in headers.items()}
    enabled = fusion.get("overflow_context")
    mode = _mode(fusion["overflow_mode"]) if "overflow_mode" in fusion else None
    if "x-fusion-overflow-context" in lower:
        mode = _mode(lower["x-fusion-overflow-context"])
        enabled = mode != "off"
    elif isinstance(enabled, str):
        mode = _mode(enabled)
        enabled = mode != "off"
    elif enabled is not None and not isinstance(enabled, bool):
        enabled = False
    deadline = lower.get("x-fusion-overflow-deadline",
                         fusion.get("overflow_deadline_seconds", fusion.get("overflow_deadline")))
    advisors = fusion.get("moa_advisors")
    return RequestOverflowDirective(enabled, mode, _seconds(deadline),
                                    None if advisors is None else advisors is True)


def read_switch_file(path: str | Path | None) -> OverflowMode | None:
    """No file configured means no override. Any unreadable override closes the gate."""
    if path is None:
        return None
    try:
        with Path(path).open(encoding="ascii") as stream:
            value = stream.read(65)
        return _mode(value) if len(value) <= 64 else "off"
    except (OSError, ValueError):
        return "off"


def resolve_overflow_policy(
    input_tokens: int,
    deploy: DeploymentOverflowConfig,
    tenant: TenantOverflowPolicy,
    request: RequestOverflowDirective,
    pool_tier: PoolTier = "green",
    active_overflow_count: int = 0,
) -> OverflowDecision:
    """RFC §3.4. An admitted 'off' decision denotes the native fast path."""
    if input_tokens <= deploy.native_context_limit:
        return OverflowDecision(True, "off", 0.0, 0, False, pool_tier)

    def reject(code: str) -> OverflowDecision:
        return OverflowDecision(False, "off", 0.0, 0, False, pool_tier, code)

    if deploy.enabled is not True:
        return reject("overflow_disabled")
    default_mode = read_switch_file(deploy.switch_file) or deploy.default_mode
    if default_mode not in _MODES or default_mode == "off":
        return reject("overflow_disabled")
    if tenant.allow_overflow is not True:
        return reject("overflow_forbidden_for_tenant")
    if request.requested_enabled is False or request.requested_mode == "off":
        return reject("overflow_opted_out")
    if tenant.default_opt_in is not True and request.requested_enabled is not True:
        return reject("overflow_opt_in_required")
    if input_tokens > min(deploy.hard_max_virtual_tokens, tenant.max_virtual_tokens):
        return reject("overflow_exceeds_virtual_limit")
    if pool_tier not in _TIERS or (pool_tier == "red" and deploy.shed_on_red_tier):
        return reject("overflow_pool_busy_shed")
    # A deployment choosing to admit red traffic still gets yellow-level limits.
    green = pool_tier == "green"
    cap = deploy.max_concurrent_green if green else deploy.max_concurrent_yellow
    if active_overflow_count < 0 or active_overflow_count >= cap:
        return reject("overflow_busy")

    mode = request.requested_mode or default_mode
    if mode not in _MODES or mode not in tenant.allowed_modes:
        return reject("overflow_forbidden_for_tenant")
    deadline = min(deploy.default_deadline_seconds, tenant.max_deadline_seconds)
    if request.requested_deadline_seconds is not None:
        deadline = min(deadline, request.requested_deadline_seconds)
    fanout = deploy.max_concurrent_green
    if not green:
        fanout = min(2, cap, max(1, fanout // 2))
    advisors = green and tenant.allow_moa_advisors is True and request.allow_moa_advisors is not False
    return OverflowDecision(True, mode, deadline, fanout, advisors, pool_tier)


# Only public labels can reach headers and errors, never arbitrary exception text.
_REJECTIONS = {
    "overflow_disabled", "overflow_forbidden_for_tenant", "overflow_opted_out",
    "overflow_opt_in_required", "overflow_exceeds_virtual_limit",
    "overflow_pool_busy_shed", "overflow_busy",
}
_EXECUTION_CODES = {
    "fixed_exceeds_target", "schema_unsupported", "tool_choice_invalid", "duplicate_json_member",
    "invalid_upstream_json", "rlm_stalled", "rlm_calc_failed", "rlm_sub_budget",
    "rlm_too_many_calls", "rlm_unknown_tool", "rlm_segment_limit", "map_truncated",
    "map_no_converge", "map_budget_exceeded", "tokenizer_unavailable", "upstream_busy_shed",
    "upstream_rejected", "upstream_size_invalid", "truncated", "worker_failed", "deadline",
    "cancelled", "strategy_unsupported", "mode_invalid", "plugins_disabled", "tier_disabled",
    "rescue_failed", "upstream_config_invalid", "invalid_request", "final_invalid",
    "rescue_error", "transport_error", "internal_error",
}
_STRATEGIES = {
    "universal-prepass-native", "universal-rlm", "universal-mapreduce",
    "universal-hybrid", "universal-rlm-fallback-mr",
}
_ROLES = {"primary_writer", "long_reader", "planner", "critic", "auditor", "synthesizer"}


def build_error_body(protocol: str, code: str) -> dict[str, Any]:
    """Return a protocol-specific HTTP 400 body with a fixed diagnostic label."""
    if code in _REJECTIONS:
        public_code = "context_length_exceeded"
        message = f"Context length exceeded ({code})."
    else:
        public_code = code if code in _EXECUTION_CODES else "invalid_request"
        message = f"Request could not be completed ({public_code})."
    error = {"type": "invalid_request_error", "message": message}
    if protocol == "anthropic":
        return {"type": "error", "error": error}
    if protocol == "openai":
        return {"error": {**error, "param": "messages", "code": public_code}}
    raise ValueError("Unsupported protocol")


def build_openai_error_body(code: str) -> dict[str, Any]:
    return build_error_body("openai", code)


def build_anthropic_error_body(code: str) -> dict[str, Any]:
    return build_error_body("anthropic", code)


def build_response_headers(
    decision: OverflowDecision, strategy: str = "", roles: Sequence[str] = ()
) -> dict[str, str]:
    native = decision.admitted and decision.mode == "off"
    headers = {"X-Fusion-Context-Path": "native" if native else "virtual"}
    if decision.pool_tier in _TIERS:
        headers["X-Fusion-Pool-Tier"] = decision.pool_tier
    if not strategy and decision.mode in ("mapreduce", "rlm", "hybrid"):
        strategy = f"universal-{decision.mode}"
    if strategy in _STRATEGIES:
        headers["X-Fusion-Overflow-Strategy"] = strategy
    labels = dict.fromkeys(role for role in roles if role in _ROLES)
    if labels:
        headers["X-Fusion-MoA-Roles"] = ",".join(labels)
    return headers
