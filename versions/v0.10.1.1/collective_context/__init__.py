"""v0.10.1.1 P0: scoped Evidence Ledger, static Context Shards, per-expert views.

Read-only, deterministic, no model calls. Default mode reproduces the
v0.10.0.1 Independent Candidate packet exactly. Ledger action classes are
lexical hints computed on the shell surface of a command (``shell_surface``).
"""

from .ledger import (
    EvidenceLedger, EvidenceUnit, ShellSurface, build_ledger, classify_action, classify_shell, content_text,
    shell_surface,
)
from .shards import DEFAULT_ACTOR_SHARDS, SHARD_TYPES, ShardCard, build_shards
from .views import (
    CANDIDATE_ACTORS, DEFAULT_BUDGETS, DEFAULT_VIEW_MODE, PACKET_FORMATS, VIEW_MODES, ExpertViews,
    build_expert_views, normalize_budgets, normalize_mode,
)

__all__ = [
    "CANDIDATE_ACTORS", "DEFAULT_ACTOR_SHARDS", "DEFAULT_BUDGETS", "DEFAULT_VIEW_MODE",
    "EvidenceLedger", "EvidenceUnit", "ExpertViews", "PACKET_FORMATS", "SHARD_TYPES", "ShardCard",
    "ShellSurface", "VIEW_MODES", "build_expert_views", "build_ledger", "build_shards", "classify_action",
    "classify_shell", "content_text", "normalize_budgets", "normalize_mode", "shell_surface",
]
