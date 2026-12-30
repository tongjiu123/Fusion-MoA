"""Request-local evidence with stable references into either source history."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import re
from typing import Any, Literal, Mapping, Sequence

from ._references import native_module

LEDGER_VERSION = "evidence_ledger.v3"
LedgerOrigin = Literal["native_history", "virtual_context"]
UnitKind = Literal["user_requirement", "tool_exchange", "virtual_shard_digest",
                   "virtual_slice", "virtual_compute"]
UnitStatus = Literal["requirement", "observed", "extracted", "verified", "conflicted"]
_CONFLICT = re.compile(r"\b(?:AMBIGUOUS|AMBIGUITY|CONFLICT)\b", re.I)


@dataclass(frozen=True)
class ProvenanceSpan:
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    shard_id: str = ""
    source_sha256: str = ""


@dataclass
class CoverageMeta:
    original_tokens_est: int = 0
    shard_count: int = 0
    omitted_ranges: tuple[tuple[int, int], ...] = ()
    unverified_slices: tuple[tuple[int, int], ...] = ()
    invalid_images_omitted: int = 0
    partial_truncated_shards: int = 0


@dataclass
class EvidenceUnit:
    ref: str
    kind: UnitKind
    order: int
    result_chars: int = 0
    first_line: str = ""
    batch: int | None = None
    tool_name: str | None = ""
    target: str | None = ""
    paths: tuple[str, ...] = ()
    action_classes: frozenset[str] = frozenset()
    written_paths: tuple[str, ...] | None = None
    error_signal: bool = False
    message: dict[str, Any] | None = None
    call: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    status: UnitStatus = "observed"
    provenance: ProvenanceSpan | None = None
    text_body: str = ""
    exact_values: tuple[str, ...] = ()
    conflict_flag: bool = False
    truncated: bool = False
    source_refs: tuple[str, ...] = ()

    def exchange(self):
        return native_module("ledger").EvidenceUnit.exchange(self)

    def observation_line(self, limit=220):
        return native_module("ledger").EvidenceUnit.observation_line(self, limit)

    def metadata(self):
        return native_module("ledger").EvidenceUnit.metadata(self)


@dataclass
class EvidenceLedger:
    origin: LedgerOrigin = "native_history"
    requirements: list[EvidenceUnit] = field(default_factory=list)
    exchanges: list[EvidenceUnit] = field(default_factory=list)
    virtual_units: list[EvidenceUnit] = field(default_factory=list)
    latest_batch_refs: tuple[str, ...] = ()
    unmatched_tool_results: int = 0
    duplicate_call_ids: int = 0
    coverage: CoverageMeta = field(default_factory=CoverageMeta)
    # Only the native view builder needs the distinction between compacted and raw history.
    _native_history: tuple[Sequence, Sequence] = field(default=((), ()), repr=False)
    workspace_outline: tuple[str, ...] = field(default=(), repr=False)

    def all_evidence_refs(self) -> tuple[str, ...]:
        return tuple(u.ref for u in (*self.requirements, *self.exchanges, *self.virtual_units))

    def conflicted_units(self) -> list[EvidenceUnit]:
        return [u for u in self.virtual_units if u.conflict_flag]

    @property
    def by_ref(self):
        return {u.ref: u for u in (*self.requirements, *self.exchanges, *self.virtual_units)}

    def modified_paths(self):
        return native_module("ledger").EvidenceLedger.modified_paths(self)

    def refs_for_exchanges(self, exchanges):
        return native_module("ledger").EvidenceLedger.refs_for_exchanges(self, exchanges)

    def summary(self) -> dict[str, Any]:
        return dict(ledger_version=LEDGER_VERSION, origin=self.origin,
                    requirements=len(self.requirements), tool_exchanges=len(self.exchanges),
                    error_signal_exchanges=sum(u.error_signal for u in self.exchanges),
                    latest_batch_count=len(self.latest_batch_refs),
                    unmatched_tool_results=self.unmatched_tool_results,
                    duplicate_call_ids=self.duplicate_call_ids,
                    virtual_units=len(self.virtual_units), conflicts=len(self.conflicted_units()),
                    shard_count=self.coverage.shard_count,
                    partial_truncated_shards=self.coverage.partial_truncated_shards)


def build_ledger_from_native(executor_messages, raw_messages) -> EvidenceLedger:
    old = native_module("ledger").build_ledger(executor_messages, raw_messages)
    return EvidenceLedger(
        requirements=[EvidenceUnit(**vars(u), status="requirement") for u in old.requirements],
        exchanges=[EvidenceUnit(**vars(u)) for u in old.exchanges],
        latest_batch_refs=old.latest_batch_refs,
        unmatched_tool_results=old.unmatched_tool_results,
        duplicate_call_ids=old.duplicate_call_ids,
        _native_history=(executor_messages, raw_messages))


def _span(vctx, record, shard_id):
    """Use the returned end of a byte-capped read, never its requested end."""
    if "char_range" in record:
        start, end = record["char_range"]
    else:
        start = record["char_start"]
        end = record.get("actual_end", record.get("char_end"))
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(vctx.text):
        raise ValueError("invalid evidence coordinates")
    if hasattr(vctx, "line_range"):
        lines = vctx.line_range(start, end)
    else:
        lines = (1 + vctx.text.count("\n", 0, start), 1 + vctx.text.count("\n", 0, end - 1))
    source = vctx.text[start:end]
    digest = sha256(source.encode()).hexdigest()
    return ProvenanceSpan(start, end, *lines, shard_id, digest), source


def _virtual_unit(vctx, record, kind, order, seq):
    span = None
    text = record.get("text_body", record.get("text"))
    if kind == "virtual_compute":
        number = record.get("seq", seq)
        if type(number) is not int or number < 0:
            raise ValueError("invalid compute sequence")
        ref = f"calc:{number}"
        if text is None:
            text = record.get("output", record.get("result", ""))
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False, sort_keys=True, allow_nan=False)
    else:
        shard_id = str(record["shard_id"]) if kind == "virtual_shard_digest" else ""
        span, source = _span(vctx, record, shard_id)
        bounds = f"{span.char_start}..{span.char_end}"
        if kind == "virtual_slice":
            ref = f"slice:{bounds}"
            if text is not None and text != source:
                raise ValueError("verbatim slice mismatch")
            text = source
        else:
            ref = f"shard:{shard_id}@{bounds}"
            if text is None:
                text = record["digest"]
    if not isinstance(text, str):
        raise ValueError("invalid evidence body")
    extracted = kind == "virtual_shard_digest"
    conflict = bool(record.get("conflict_flag") or (extracted and _CONFLICT.search(text)))
    status = "conflicted" if conflict else "extracted" if extracted else "observed"
    return EvidenceUnit(
        ref, kind, order, result_chars=len(text), first_line=text.partition("\n")[0][:220],
        status=status, provenance=span, text_body=text,
        exact_values=tuple(map(str, record.get("exact_values", ()))),
        conflict_flag=conflict, truncated=bool(record.get("truncated") or record.get("has_more")),
        source_refs=tuple(record.get("source_refs", ())))


def build_ledger_from_virtual(vctx: Any, shard_digests: Sequence[Mapping[str, Any]],
                              verbatim_slices: Sequence[Mapping[str, Any]],
                              compute_records: Sequence[Mapping[str, Any]],
                              coverage: CoverageMeta) -> EvidenceLedger:
    ledger = EvidenceLedger(origin="virtual_context", coverage=coverage)
    # Documents may themselves be user turns. Keep their indices, not another copy
    # of the corpus. The sidecar has already separated the current task.
    users = [i for i, m in enumerate(getattr(vctx, "messages", ())) if m.get("role") == "user"]
    task = getattr(vctx, "current_task", "") or getattr(vctx, "question", "")
    if task and not users:
        users = [0]
    for index in users:
        text = task[:4096] if index == users[-1] else ""
        ledger.requirements.append(EvidenceUnit(
            f"user:{index}", "user_requirement", index, result_chars=len(text),
            status="requirement", text_body=text, message={"role": "user", "content": text},
            truncated=index != users[-1] or len(task) > len(text)))
    ledger.workspace_outline = tuple(
        f"{s.seg_id}@{s.char_start}..{s.char_end} {s.title[:100]}"
        for s in getattr(vctx, "segments", ())[:40])
    seen = {}
    for kind, records in (("virtual_shard_digest", shard_digests),
                          ("virtual_slice", verbatim_slices),
                          ("virtual_compute", compute_records)):
        for seq, record in enumerate(records):
            unit = _virtual_unit(vctx, record, kind, len(ledger.virtual_units), seq)
            if unit.ref in seen:
                if kind == "virtual_slice" and seen[unit.ref].text_body == unit.text_body:
                    continue
                raise ValueError("duplicate virtual evidence reference")
            seen[unit.ref] = unit
            ledger.virtual_units.append(unit)
    return ledger
