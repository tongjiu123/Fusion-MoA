"""Versioned research contracts; rewards only enter through external Feedback."""

from __future__ import annotations

import math
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


EVENT_SCHEMA = "fusion.collective.event.v1"
FEEDBACK_SCHEMA = "fusion.collective.feedback.v1"
ACTIONS = {
    "NO_COLLABORATION": (), "D16_ONLY": ("D16",), "D9_ONLY": ("D9",),
    "D13_ONLY": ("D13",), "D16_D9": ("D16", "D9"),
    "D16_D13": ("D16", "D13"), "D9_D13": ("D9", "D13"),
    "FULL_PANEL": ("D16", "D9", "D13"),
}
ActionName = Literal["NO_COLLABORATION", "D16_ONLY", "D9_ONLY", "D13_ONLY",
                     "D16_D9", "D16_D13", "D9_D13", "FULL_PANEL"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfiguration(Contract):
    executor: str
    experts: dict[str, str]
    executor_token_cap: int
    executor_timeout_seconds: float
    request_sampling: dict[str, Any]
    panel_strategy: Literal["legacy", "proposal_review"]
    memo_profile: dict[str, Any]
    auxiliary_profiles: dict[str, dict[str, Any]]


class DecisionState(Contract):
    """Structural observations only; not a model-written task summary."""
    message_count: int = Field(ge=0)
    user_message_count: int = Field(ge=0)
    tool_calls_observed: int = Field(ge=0)
    tool_results_observed: int = Field(ge=0)
    matched_tool_results: int = Field(ge=0)
    context_content_chars: int = Field(ge=0)
    prior_completed_requests: int = Field(ge=0)
    prior_collaboration_events: int = Field(ge=0)
    prior_expert_completions: dict[str, int]
    prior_reported_completion_tokens: int | None
    prior_calls_missing_usage: int = Field(ge=0)
    prior_model_errors: int = Field(ge=0)
    prior_length_responses: int = Field(ge=0)
    history_scope: Literal["process_local_completed_requests", "request_only_no_linkage"]
    execution_phase: Literal["tool_continuation", "request_without_tool_observations"]
    collaboration_allowed: bool
    auxiliary_budget_seconds: float = Field(ge=0)
    remaining_task_budget_seconds: None
    model_configuration: ModelConfiguration
    trigger_reason: str
    requested_mode: Literal["auto", "initial_panel", "always", "panel_once"]
    stall_observed: bool
    compact_reused: bool
    compact_status: str
    effective_message_count: int = Field(ge=0)
    remaining_event_seconds: float = Field(ge=0)


class Action(Contract):
    name: ActionName
    members: list[Literal["D12", "D16", "D9", "D13"]]
    topology: Literal["none", "parallel_consultation"]
    auxiliary_seconds: float = Field(ge=0)
    max_tokens_by_actor: dict[str, int | None]
    policy_version: str
    trained: Literal[False] = False
    applicable: bool
    conditions: list[str]

    @model_validator(mode="after")
    def consistent_action(self):
        if tuple(self.members) != ACTIONS[self.name]:
            raise ValueError("members must match the named action")
        if self.topology != ("parallel_consultation" if self.members else "none"):
            raise ValueError("topology must match selected members")
        if not math.isfinite(self.auxiliary_seconds):
            raise ValueError("budget must be finite")
        if any(n is not None and (isinstance(n, bool) or n < 0) for n in self.max_tokens_by_actor.values()):
            raise ValueError("token budgets must be nonnegative integers")
        return self


class Event(Contract):
    schema_version: Literal["fusion.collective.event.v1"]
    event_type: Literal["decision_state", "shadow_action", "actual_action", "expert_completion",
                        "executor_action", "resource_cost", "request_end"]
    event_id: UUID
    observer_session_id: UUID
    run_id: UUID
    trial_id: UUID
    attempt_id: UUID
    task_id: UUID
    request_id: UUID
    decision_id: UUID
    collaboration_id: UUID | None
    scope_kind: Literal["attempt", "request_only"]
    sequence: int = Field(ge=1, strict=True)
    observed_at_ns: int = Field(ge=0, strict=True)
    evidence_kind: Literal["observational"]
    data: dict[str, Any]


class Feedback(Contract):
    schema_version: Literal["fusion.collective.feedback.v1"]
    feedback_id: UUID
    run_id: UUID
    trial_id: UUID
    attempt_id: UUID
    source_kind: Literal["verifier", "harness", "operator"]
    source_ref: UUID
    score_status: Literal["scored", "unscored", "missing"]
    outcome: Literal["pass", "fail"] | None
    reward: float | None = Field(strict=True)
    termination: Literal["completed", "censored", "infra_error", "cancelled", "not_run", "unknown"]

    @model_validator(mode="after")
    def explicit_score(self):
        if self.score_status == "scored":
            if self.reward is None or not math.isfinite(self.reward):
                raise ValueError("scored feedback requires a finite external reward")
        elif self.reward is not None:
            raise ValueError("unscored/missing feedback must not invent a reward")
        return self
