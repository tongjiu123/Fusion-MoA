"""B0 assignment and environment evidence, separate from observational M2-A events."""

from __future__ import annotations

import math
from typing import Any, Literal
from uuid import UUID

from pydantic import Field, model_validator
from collective_research.contracts import Contract, ActionName, ACTIONS


FOUR_ARMS = ["NO_COLLABORATION", "D16_ONLY", "D9_ONLY", "D16_D9"]


class ResumeProtocolError(ValueError):
    """Resume/capture binding failed, distinct from an ordinary execution error."""


class ResourceInventory(Contract):
    declared_complete: bool
    quiescent: bool
    isolation: Literal["trusted_local_file_tools", "external_harness_sandbox"]
    sqlite_files: list[str] = Field(default_factory=list)
    background_pids: list[int] = Field(default_factory=list)
    external_databases: list[str] = Field(default_factory=list)
    network_services: list[str] = Field(default_factory=list)
    external_side_effects: list[str] = Field(default_factory=list)


class DecisionPoint(Contract):
    registration_id: UUID
    external_request_index: int = Field(ge=1, strict=True)
    selected_before_outcome: Literal[True]
    pending_tool_operations: Literal[0]
    native_harness_checkpoint: bool


class VerifierSpec(Contract):
    command: list[str] = Field(min_length=1)
    official: bool


class ExperimentProtocol(Contract):
    schema_version: Literal["fusion.intervention.protocol.v1"]
    protocol_id: UUID
    run_id: UUID
    group_id: UUID
    decision: DecisionPoint
    arms: list[ActionName] = Field(default_factory=lambda: list(FOUR_ARMS))
    randomization: Literal["complete_block_random_permutation"]
    seed: int = Field(strict=True)
    remaining_agent_seconds: float = Field(gt=0, allow_inf_nan=False)
    verifier_seconds: float = Field(gt=0, allow_inf_nan=False)
    memo_condition: Literal["shared_precomputed"]
    followup_policy: Literal["inherited_auto"]
    domain: Literal["synthetic", "real_harness"]
    authorized_isolated_research: Literal[True]
    verifier: VerifierSpec | None = None

    @model_validator(mode="after")
    def unique_arms(self):
        if len(self.arms) < 2 or len(set(self.arms)) != len(self.arms):
            raise ValueError("a block requires distinct pre-registered arms")
        return self


class SharedMemo(Contract):
    schema_version: Literal["fusion.intervention.memo.v1"]
    memo_id: UUID
    condition: Literal["shared_precomputed"]
    content: str = Field(min_length=1)
    finish_reason: Literal["stop"]
    elapsed_seconds: float = Field(ge=0, allow_inf_nan=False)
    auxiliary_budget_seconds: float = Field(gt=0, allow_inf_nan=False)
    review_budget_seconds: float = Field(ge=0, allow_inf_nan=False)
    usage: dict[str, int | None]
    source: Literal["measured_d12_generation", "synthetic_model_transport"]

    @model_validator(mode="after")
    def residual_budget(self):
        if not self.content.strip():
            raise ValueError("shared Memo must be completed and nonempty")
        if not math.isclose(self.review_budget_seconds,
                            max(0.0, self.auxiliary_budget_seconds - self.elapsed_seconds), abs_tol=1e-6):
            raise ValueError("review budget must retain the common residual auxiliary allowance")
        return self


class SnapshotManifest(Contract):
    schema_version: Literal["fusion.intervention.snapshot.v1"]
    snapshot_id: UUID
    configuration_id: UUID
    protocol: ExperimentProtocol
    resources: ResourceInventory
    environment_id: str
    harness_adapter: str
    restore_supported: bool
    restore_checks: list[str]
    artifacts: dict[str, str]
    # This is a private experimental capture: raw dialogue/native state stays
    # here, never in the default cross-task learning export.


class Assignment(Contract):
    schema_version: Literal["fusion.intervention.assignment.v1"]
    assignment_id: UUID
    snapshot_id: UUID
    configuration_id: UUID
    protocol_id: UUID
    block_id: UUID
    run_id: UUID
    group_id: UUID
    trial_id: UUID
    attempt_id: UUID
    action: ActionName
    members: list[str]
    order_index: int = Field(ge=0)
    block_size: int = Field(ge=2)
    seed: int
    randomization: Literal["complete_block_random_permutation"]
    randomization_unit: Literal["execution_slot_within_block"]
    marginal_assignment_probability: float = Field(gt=0, le=1)
    conditional_assignment_probability: float = Field(gt=0, le=1)
    arm_inclusion_probability: Literal[1.0]
    memo_id: UUID
    memo_condition: Literal["shared_precomputed"]
    followup_policy: Literal["inherited_auto"]

    @model_validator(mode="after")
    def assignment_consistent(self):
        if self.members != list(ACTIONS[self.action]):
            raise ValueError("assigned members must match action")
        if self.order_index >= self.block_size:
            raise ValueError("order outside block")
        if not math.isclose(self.marginal_assignment_probability, 1 / self.block_size):
            raise ValueError("wrong marginal slot-assignment probability")
        if not math.isclose(self.conditional_assignment_probability, 1 / (self.block_size - self.order_index)):
            raise ValueError("wrong without-replacement conditional probability")
        return self


class ExternalOutcome(Contract):
    schema_version: Literal["fusion.intervention.outcome.v1"]
    outcome_id: UUID
    attempt_id: UUID
    source_ref: UUID
    source_kind: Literal["external_verifier"]
    official: bool
    verifier_status: Literal["completed", "timeout", "error", "not_run", "missing"]
    score_status: Literal["scored", "unscored", "missing"]
    reward: float | None = Field(strict=True)
    outcome: Literal["pass", "fail"] | None
    agent_termination: Literal["completed", "censored", "infra_error", "cancelled", "not_run"]
    elapsed_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def explicit_result(self):
        if self.score_status == "scored":
            if self.verifier_status != "completed" or self.reward is None or not math.isfinite(self.reward):
                raise ValueError("scored result requires an external completed verifier reward")
        elif self.reward is not None:
            raise ValueError("missing or unscored result must retain null reward")
        return self


class BranchRecord(Contract):
    schema_version: Literal["fusion.intervention.branch.v1"]
    assignment: Assignment
    domain: Literal["synthetic", "real_harness"]
    evidence_type: Literal["executed_intervention", "information_injection", "invalid_execution", "not_executed"]
    environment_restored: bool
    harness_resumed: bool
    intervention_consumed: bool
    dispatch: list[dict[str, Any]]
    expert_completions: list[dict[str, Any]]
    outcome: ExternalOutcome
    resources: dict[str, Any]
    protocol_errors: list[str]


class BlockPlan(Contract):
    schema_version: Literal["fusion.intervention.block.v1"]
    block_id: UUID
    snapshot_id: UUID
    configuration_id: UUID
    protocol: ExperimentProtocol
    memo: SharedMemo
    assignments: list[Assignment]

    @model_validator(mode="after")
    def balanced_block(self):
        if len(self.assignments) != len(self.protocol.arms):
            raise ValueError("all pre-registered branches must be assigned")
        if sorted(a.action for a in self.assignments) != sorted(self.protocol.arms):
            raise ValueError("block arms differ from pre-registered protocol")
        if sorted(a.order_index for a in self.assignments) != list(range(len(self.assignments))):
            raise ValueError("block order must be a permutation")
        for field in ("assignment_id", "attempt_id", "trial_id"):
            if len({getattr(a, field) for a in self.assignments}) != len(self.assignments):
                raise ValueError("each branch must have independent identifiers")
        for a in self.assignments:
            if (a.block_id != self.block_id or a.snapshot_id != self.snapshot_id or
                a.configuration_id != self.configuration_id or a.memo_id != self.memo.memo_id or
                a.protocol_id != self.protocol.protocol_id or a.run_id != self.protocol.run_id or
                a.group_id != self.protocol.group_id or a.block_size != len(self.assignments) or
                a.seed != self.protocol.seed or a.followup_policy != self.protocol.followup_policy):
                raise ValueError("assignment is not bound to this frozen block")
        return self


class BlockRegistration(Contract):
    schema_version: Literal["fusion.intervention.registration.v1"]
    block_id: UUID
    snapshot_id: UUID
    configuration_id: UUID
    protocol: ExperimentProtocol
    status: Literal["registered_before_memo"]
