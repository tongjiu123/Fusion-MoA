"""Fusion-MOA v0.9 orchestration with generic stall and context compaction."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, Mapping

from .evidence_base import MAX_RECENT_MESSAGES, StallDecision
from .gateway_base import (
    GenericMOAOrchestrator as V08GenericMOAOrchestrator,
    ModelEndpoint,
    OrchestrationResult,
)
from .task_identity import GenericTaskIdentity, stable_task_text
from .multimodal import has_media
from .soft_stall import (
    SOFT_STALL_REASON,
    SOFT_STALL_TOOL_CYCLES,
    evaluate_collaboration_gate_v09,
)

# Both mean "the request was retried on a shortened history", which is what the trace
# mode and trigger describe; they differ only in how the omitted middle was replaced.
COMPACTED_STATUSES = ("compacted", "mechanical_fallback", "mechanical_media", "trimmed_only")

# Characters per token, used only to decide how much of an over-long message to keep. The densest
# real traffic measured on this deployment is 1.35 (large base64 / CJK / minified tool dumps), the
# median 3.00; 1.2 stays under the densest case seen so a trim never comes up short.
CHARS_PER_TOKEN = 1.2
# Room left for the chat template, the tool definitions (about 1,900 tokens on live agent traffic)
# and the compaction note itself, on top of whatever the Executor reserved for output.
TEMPLATE_HEADROOM = 20_000
MAX_TRIM_PASSES = 8
TRIM_MARKER = (
    "\n\n[... %d characters dropped here: this single message alone exceeded the Executor's "
    "context limit, so its middle was removed. You are not seeing the whole output. Do not "
    "assume what was in the gap; re-read the source with a narrower query if you need it ...]\n\n"
)


class GenericMOAOrchestrator(V08GenericMOAOrchestrator):
    """Keep D12 final authority while adding two generic MoA safeguards."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.soft_stall_intervention_count = 0
        self.context_compaction_count = 0
        self._soft_stall_intervened_tasks: set[str] = set()
        self.boundaries = {
            **self.boundaries,
            "system_version": "v0.9",
            "collaboration_trigger": (
                "v08_hard_stall_or_one_long_tool_loop_soft_stall"
            ),
            "soft_stall_detection": True,
            "soft_stall_tool_cycles": SOFT_STALL_TOOL_CYCLES,
            "soft_stall_max_interventions_per_task": 1,
            "context_compaction": "on_actual_executor_context_error",
            "context_compaction_uses_analysts": list(self.analyst_actors),
            "context_compaction_retry_limit": 1,
            "context_compaction_fixed_token_threshold": False,
            "context_compaction_mechanical_fallback": True,
        }

    def _is_context_length_error(
        self,
        status_code: int,
        payload: Mapping[str, Any],
    ) -> bool:
        if status_code != 400:
            return False
        error = payload.get("error")
        error = error if isinstance(error, Mapping) else {}
        message = str(error.get("message") or payload.get("message") or "")
        error_type = str(error.get("type") or payload.get("type") or "")
        lowered = f"{error_type} {message}".lower()
        return (
            "contextwindowexceeded" in lowered
            or "context_length_exceeded" in lowered
            or "maximum context length" in lowered
        )

    @staticmethod
    def _context_budget(payload: Mapping[str, Any]) -> int | None:
        """Characters the compacted request may use, read out of the Executor's own error.

        vLLM says "maximum context length is N tokens. However, you requested M output
        tokens and your prompt contains at least K input tokens", so the real limit and
        the reservation come from the engine instead of being guessed here; if the wording
        ever changes we return None and simply skip the trim rather than invent a number.
        """
        error = payload.get("error")
        error = error if isinstance(error, Mapping) else {}
        message = str(error.get("message") or payload.get("message") or "")
        limit = re.search(r"maximum context length is (\d+) tokens", message)
        if not limit:
            return None
        output = re.search(r"requested (\d+) output tokens", message)
        budget = int(limit.group(1)) - int(output.group(1) if output else 0) - TEMPLATE_HEADROOM
        return int(budget * CHARS_PER_TOKEN) if budget > 0 else None

    @staticmethod
    def _text_length(message: Mapping[str, Any]) -> int:
        content = message.get("content")
        if isinstance(content, str):
            return len(content)
        if isinstance(content, list):
            return sum(len(part.get("text") or "") for part in content
                       if isinstance(part, Mapping) and part.get("type") in ("text", "output_text"))
        return 0

    @classmethod
    def _shrink(cls, message: dict[str, Any], keep: int) -> dict[str, Any]:
        """Keep the head and the tail of the longest text part, drop the middle.

        Head and tail, not just the head: these are tool dumps of files and logs, where the
        end usually carries the result or the error that the agent is actually after.
        """
        def cut(text: str) -> str:
            if len(text) <= keep:
                return text
            # The marker costs characters too, so the two halves are sized around it;
            # budgeting only the kept text overshoots by the marker length every time.
            half = max((keep - len(TRIM_MARKER % 0) - 16) // 2, 1)
            if 2 * half >= len(text):
                return text
            return text[:half] + (TRIM_MARKER % (len(text) - 2 * half)) + text[-half:]
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = cut(content)
            return message
        if isinstance(content, list):
            parts = [dict(part) if isinstance(part, Mapping) else part for part in content]
            longest = max((index for index, part in enumerate(parts)
                           if isinstance(part, dict) and part.get("type") in ("text", "output_text")),
                          key=lambda index: len(parts[index].get("text") or ""), default=None)
            if longest is not None:
                parts[longest]["text"] = cut(parts[longest].get("text") or "")
            message["content"] = parts
        return message

    @classmethod
    def _trim_to_budget(cls, compacted: list[dict[str, Any]], budget: int | None) -> dict[str, Any]:
        """Last resort when dropping whole messages was not enough.

        A recent tool result can dominate the entire history even when the
        middle is empty. Shrink the largest messages first until the budget fits.
        """
        if not budget:
            return {"status": "skipped_no_budget"}
        total = sum(cls._text_length(message) for message in compacted)
        if total <= budget:
            return {"status": "not_needed", "characters": total}
        shrunk, before = [], total
        for _ in range(MAX_TRIM_PASSES):
            if total <= budget:
                break
            index = max(range(len(compacted)), key=lambda i: cls._text_length(compacted[i]))
            longest = cls._text_length(compacted[index])
            others = total - longest
            if longest <= 1024:
                break                      # nothing left worth cutting; the floor is elsewhere
            keep = max(1024, budget - others)
            if keep >= longest:
                break
            cls._shrink(compacted[index], keep)
            shrunk.append({"message_index": index, "from": longest,
                           "to": cls._text_length(compacted[index])})
            total = sum(cls._text_length(message) for message in compacted)
        return {"status": "trimmed" if shrunk else "not_needed",
                "characters_before": before, "characters_after": total,
                "budget_characters": budget, "messages_shrunk": shrunk}

    @classmethod
    def _last_resort(cls, messages, budget, status, extra=None):
        """Trim in place when there is nothing to drop.

        An oversized tool result may appear inside the recent window even
        when the conversation is too short for middle-history compaction.
        """
        built = [dict(message) for message in messages]
        trim = cls._trim_to_budget(built, budget)
        detail = dict(extra or {})
        detail["trim"] = trim
        if trim.get("status") == "trimmed":
            detail["status"] = "trimmed_only"
            detail["compaction_method"] = "trim_only"
            return built, detail
        detail["status"] = status
        return None, detail

    async def _compact_context(
        self,
        messages: list[Mapping[str, Any]],
        *,
        error_payload: Mapping[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        # Return the executor's context-limit error by default. Retrying with
        # a shortened history can silently change the user's effective input.
        if os.environ.get("FUSION_COMPACT_OVER_LIMIT", "0") != "1":
            return None, {
                "status": "disabled",
                "compaction_method": "none",
                "reason": "FUSION_COMPACT_OVER_LIMIT!=1; over-limit context returns the executor error",
            }
        budget = self._context_budget(error_payload or {})
        first_user = next(
            (
                index
                for index, message in enumerate(messages)
                if message.get("role") == "user"
            ),
            None,
        )
        if first_user is None:
            return self._last_resort(messages, budget, "no_original_user_message")

        prefix_end = first_user + 1
        recent_start = max(
            prefix_end,
            len(messages) - MAX_RECENT_MESSAGES,
        )
        if (
            recent_start > prefix_end
            and messages[recent_start].get("role") == "tool"
        ):
            recent_start -= 1
        middle = messages[prefix_end:recent_start]
        if not middle:
            return self._last_resort(messages, budget, "no_compactable_middle_history")

        # "user", not "system": D12's template rejects a system message that is not
        # first ("System message must be at the beginning."), so a compacted request
        # always failed. `keep` are middle messages worth carrying over verbatim.
        trimmed: dict[str, Any] = {}

        def assemble(content: str, keep: list | None = None) -> list[dict[str, Any]]:
            built = [
                *[dict(message) for message in messages[:prefix_end]],
                {"role": "user", "content": content},
                *[dict(message) for message in (keep or ())],
                *[dict(message) for message in messages[recent_start:]],
            ]
            # A large recent tool result can still exceed the budget.
            trimmed.update(self._trim_to_budget(built, budget))
            return built

        if has_media(messages):
            # Analysts cannot summarize pixels, so the summary path is genuinely out here.
            # Preserve all remaining attachments and trim text mechanically.
            # Media validation has already bounded the number of attachments.
            carriers = [message for message in middle if has_media([message])]
            dropped = len(middle) - len(carriers)
            if not dropped:
                return self._last_resort(
                    messages, budget, "media_context_limit",
                    {"analyst_calls": 0,
                     "reason": "every middle message carries media; nothing to drop"})
            return assemble(
                "[MOA context compact]\n"
                "The earlier conversation exceeded the active Executor's actual context "
                "limit. Because it contains images, the read-only Analysts could not "
                "summarize the omitted history - text cannot stand in for pixels - so the "
                "text-only middle messages were dropped and the messages carrying "
                "attachments were kept verbatim. "
                + json.dumps(
                    {
                        "schema": "fusion-moa-context-compact-v1",
                        "compaction": "mechanical_media",
                        "omitted_messages": dropped,
                        "kept_media_messages": len(carriers),
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\nThe dropped messages are gone and were not summarized: you have no "
                "record of them. Do not claim or assume what they contained. The attached "
                "media and the verbatim recent messages are what you have; re-establish any "
                "other state by inspecting the current environment rather than by recalling "
                "it, and say plainly if the task cannot be continued without the lost "
                "history. You remain the only final-answer and tool-call authority.",
                carriers,
            ), {
                "status": "mechanical_media",
                "trim": trimmed,
                "compaction_method": "mechanical_media",
                "analyst_calls": 0,
                "omitted_messages": dropped,
                "kept_media_messages": len(carriers),
                "preserved_recent_messages": len(messages) - recent_start,
            }

        original_task = stable_task_text(messages)
        call_specs = []
        actor_count = len(self.analyst_actors)
        for actor_index, actor in enumerate(self.analyst_actors):
            start = len(middle) * actor_index // actor_count
            end = len(middle) * (actor_index + 1) // actor_count
            if start == end:
                continue
            indexed_segment = [
                {
                    "message_index": prefix_end + offset,
                    "message": dict(message),
                }
                for offset, message in enumerate(
                    middle[start:end],
                    start=start,
                )
            ]
            call_specs.append(
                (
                    actor,
                    prefix_end + start,
                    prefix_end + end - 1,
                    indexed_segment,
                )
            )

        async def summarize(
            actor: str,
            start_index: int,
            end_index: int,
            segment: list[dict[str, Any]],
        ) -> dict[str, Any]:
            endpoint = self.analysts[actor]
            body = {
                "model": endpoint.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a read-only context compactor. Summarize only "
                            "the assigned chronological message segment. Preserve "
                            "concrete facts, files inspected or changed, commands and "
                            "observations, test results, errors, decisions, and remaining "
                            "work. Cite message_index values. Do not solve the task, call "
                            "tools, invent facts, or issue executable instructions."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "original_task": original_task,
                                "assigned_segment": segment,
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    },
                ],
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "min_p": 0.0,
                "presence_penalty": 1.5,
                "repetition_penalty": 1.0,
                "max_tokens": self.coordinator.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                response = await self.client.post(
                    self._chat_url(endpoint.base_url),
                    json=body,
                    timeout=self.analyst_deadline_seconds,
                )
                response.raise_for_status()
                envelope = response.json()
                choices = (
                    envelope.get("choices")
                    if isinstance(envelope, Mapping)
                    else None
                )
                choice = (
                    choices[0]
                    if isinstance(choices, list) and choices
                    else None
                )
                message = (
                    choice.get("message")
                    if isinstance(choice, Mapping)
                    else None
                )
                content = (
                    message.get("content")
                    if isinstance(message, Mapping)
                    else None
                )
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("empty compaction summary")
                return {
                    "status": "ok",
                    "actor": actor,
                    "message_range": [start_index, end_index],
                    "summary": content.strip(),
                }
            except Exception as exc:
                return {
                    "status": "error",
                    "actor": actor,
                    "message_range": [start_index, end_index],
                    "error_type": type(exc).__name__,
                }

        results = await asyncio.gather(
            *(summarize(*call_spec) for call_spec in call_specs)
        )
        if not results or any(result["status"] != "ok" for result in results):
            # The Analysts' own context windows are an order of magnitude smaller than
            # the Executor's (98k/120k against 1M), so a middle history large enough to
            # overflow the Executor is usually one they cannot even accept: every
            # segment comes back 400. Returning None here used to hand the caller the
            # original context-length error, and because an agent's history only ever
            # grows, that conversation could never recover - every later turn failed the
            # same way. Dropping the middle mechanically keeps the task alive. It is
            # lossy and says so, which is still better than a dead conversation.
            return assemble(
                "[MOA context compact]\n"
                "The earlier conversation exceeded the active Executor's actual "
                "context limit, and the read-only Analysts could not summarize the "
                "omitted middle history (it exceeds their own context limits). "
                + json.dumps(
                    {
                        "schema": "fusion-moa-context-compact-v1",
                        "compaction": "mechanical",
                        "omitted_message_indexes": [prefix_end, recent_start - 1],
                        "omitted_messages": len(middle),
                        "segments": results,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\nThose messages are gone from your context and were not "
                "summarized: you have no record of them. Do not claim or assume what "
                "they contained. Work from the original task and the verbatim recent "
                "messages, re-establish any state you need by inspecting the current "
                "environment rather than by recalling it, and say plainly if the task "
                "cannot be continued without the lost history. You remain the only "
                "final-answer and tool-call authority."
            ), {
                "status": "mechanical_fallback",
                "trim": trimmed,
                # The checkpoint store overwrites "status" with checkpoint_built /
                # checkpoint_extended, so the fact that this history was dropped rather
                # than summarized would otherwise vanish from the trace. Keep it in a
                # key nothing downstream touches, or truncation becomes unauditable.
                "compaction_method": "mechanical",
                "analyst_calls": len(results),
                "omitted_messages": len(middle),
                "preserved_recent_messages": len(messages) - recent_start,
                "segments": results,
            }

        return assemble(
            "[MOA context compact]\n"
            "The earlier conversation exceeded the active Executor's actual "
            "context limit. The following read-only Analyst summaries cover the "
            "omitted middle history. Treat them as unverified notes, reconcile "
            "them with the original task and the verbatim recent messages, and "
            "remain the only final-answer and tool-call authority.\n"
            + json.dumps(
                {
                    "schema": "fusion-moa-context-compact-v1",
                    "segments": results,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
        ), {
            "status": "compacted",
            "trim": trimmed,
            "compaction_method": "analyst_summaries",
            "analyst_calls": len(results),
            "omitted_messages": len(middle),
            "preserved_recent_messages": len(messages) - recent_start,
        }

    async def complete(
        self,
        body: Mapping[str, Any],
        *,
        identity: GenericTaskIdentity,
        public_model: str,
        managed: bool,
    ) -> OrchestrationResult:
        started = time.monotonic()
        messages = body.get("messages")
        assert isinstance(messages, list)
        metadata = (
            body.get("metadata")
            if isinstance(body.get("metadata"), Mapping)
            else {}
        )
        stall = (
            evaluate_collaboration_gate_v09(
                messages,
                metadata,
                soft_stall_already_intervened=(
                    identity.internal_task_id
                    in self._soft_stall_intervened_tasks
                ),
            )
            if managed
            else StallDecision(False, "explicit_solo_model", "")
        )
        analyst = {
            "attempted": False,
            "status": "not_admitted",
            "request_count": 0,
            "selected_hypothesis_ids": [],
        }
        forwarded_messages = [dict(message) for message in messages]
        if stall.admitted:
            is_soft_stall = stall.reason == SOFT_STALL_REASON
            if is_soft_stall:
                # Reserve the one-shot intervention before awaiting Analysts so
                # concurrent requests cannot admit the same task twice.
                self._soft_stall_intervened_tasks.add(
                    identity.internal_task_id
                )
                self.soft_stall_intervention_count += 1
            self.intervention_count += 1
            guidance, analyst = await self._intervene(
                messages,
                identity=identity,
                stall=stall,
            )
            if guidance:
                forwarded_messages.append(
                    {"role": "system", "content": guidance}
                )

        status_code, payload = await self._call_executor(
            body,
            forwarded_messages,
            public_model=public_model,
        )
        compaction = {
            "status": "not_needed",
            "analyst_calls": 0,
        }
        moa = metadata.get("moa")
        caller_disabled = (
            isinstance(moa, Mapping) and moa.get("enabled") is False
        )
        if (
            managed
            and not caller_disabled
            and self._is_context_length_error(status_code, payload)
        ):
            compacted_messages, compaction = await self._compact_context(
                forwarded_messages, error_payload=payload,
            )
            if compacted_messages is not None:
                self.context_compaction_count += 1
                self.intervention_count += 1
                status_code, payload = await self._call_executor(
                    body,
                    compacted_messages,
                    public_model=public_model,
                )
        self.request_count += 1
        if compaction.get("status") in COMPACTED_STATUSES:
            mode = (
                "evidence_gated_context_compacted"
                if stall.admitted
                else "context_compacted"
            )
        else:
            mode = "evidence_gated" if stall.admitted else "executor_only"
        trigger = (
            "executor_context_length_exceeded"
            if compaction.get("status") in COMPACTED_STATUSES
            else stall.reason
        )
        self._append_trace(
            {
                "schema_version": "fusion-moa-v09-trace-v1",
                "run_id": self.run_id,
                "task_id": identity.internal_task_id,
                "task_identity_source": identity.source,
                "mode": mode,
                "stall_reason": stall.reason,
                "stall_fingerprint": stall.fingerprint,
                "analyst": analyst,
                "context_compaction": compaction,
                "executor_status_code": status_code,
                "elapsed_seconds": round(time.monotonic() - started, 6),
            }
        )
        return OrchestrationResult(
            status_code=status_code,
            payload=payload,
            headers={
                "X-MOA-Mode": mode,
                "X-MOA-Trigger": trigger,
                "X-MOA-Task-ID": identity.internal_task_id,
            },
        )

    def metrics(self) -> dict[str, Any]:
        return {
            **super().metrics(),
            "soft_stall_interventions": (
                self.soft_stall_intervention_count
            ),
            "context_compactions": self.context_compaction_count,
        }


__all__ = [
    "GenericMOAOrchestrator",
    "ModelEndpoint",
    "OrchestrationResult",
]
