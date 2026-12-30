"""Keep Anthropic SSE alive and forward caller-supplied Fusion controls."""
import asyncio
import os
from contextlib import suppress
from urllib.parse import urlsplit

from litellm.integrations.custom_logger import CustomLogger

if os.environ.get('FUSION_TERMINAL_COMPAT') == '1':
    from stream_compat import install
    install()


class AnthropicHeartbeat(CustomLogger):
    def log_pre_api_call(self, model, messages, kwargs):
        if os.environ.get('FUSION_TERMINAL_COMPAT') == '1':
            from stream_compat import install
            install()
        params = kwargs.get("litellm_params") or {}
        if params.get("custom_llm_provider") != "openai":
            return
        request = params.get("proxy_server_request") or {}
        outgoing = (kwargs.get("additional_args") or {}).get("complete_input_dict")
        if not isinstance(outgoing, dict) or not isinstance(outgoing.get("messages"), list):
            return
        if os.environ.get('FUSION_TERMINAL_COMPAT') == '1':
            from stream_compat import normalize_reasoning_history
            outgoing['messages'] = normalize_reasoning_history(outgoing['messages'])

        # LiteLLM flattens a single Anthropic tool-result image to a data URL.
        # Restore its content type so vLLM receives pixels rather than Base64 text.
        for message in outgoing["messages"]:
            content = message.get("content")
            if (message.get("role") == "tool" and isinstance(content, str)
                    and content.startswith("data:image/")):
                message["content"] = [{"type": "image_url", "image_url": {"url": content}}]

        original_body = request.get("body") or {}
        if not isinstance(original_body, dict):
            return
        metadata = original_body.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}

        # LiteLLM passes outgoing as keyword arguments to the OpenAI SDK.
        # Gateway-specific fields belong in extra_body for SDK serialization.
        extra_body = outgoing.get("extra_body")
        if not isinstance(extra_body, dict):
            extra_body = {}
        fusion_controls = {}
        chat_kwargs = original_body.get("chat_template_kwargs")
        if isinstance(chat_kwargs, dict):
            merged_chat_kwargs = {}
            for existing in (extra_body.get("chat_template_kwargs"),
                             outgoing.pop("chat_template_kwargs", None)):
                if isinstance(existing, dict):
                    merged_chat_kwargs.update(existing)
            merged_chat_kwargs.update(chat_kwargs)
            fusion_controls["chat_template_kwargs"] = merged_chat_kwargs
        reasoning_effort = original_body.get("reasoning_effort")
        if isinstance(reasoning_effort, str):
            outgoing["reasoning_effort"] = reasoning_effort
            if "reasoning_effort" in extra_body:
                fusion_controls["reasoning_effort"] = reasoning_effort
        thinking_budget = original_body.get("thinking_token_budget")
        if isinstance(thinking_budget, int) and not isinstance(thinking_budget, bool):
            fusion_controls["thinking_token_budget"] = thinking_budget
        metadata_moa = metadata.get("moa")
        top_level_moa = original_body.get("moa")
        if isinstance(metadata_moa, dict) or isinstance(top_level_moa, dict):
            fusion_controls["moa"] = {
                **(metadata_moa if isinstance(metadata_moa, dict) else {}),
                **(top_level_moa if isinstance(top_level_moa, dict) else {}),
            }
        if fusion_controls:
            outgoing["extra_body"] = {**extra_body, **fusion_controls}

        if "task_id" in metadata:
            # An explicit field wins even when empty/invalid; never fall back
            # to a header, user/account identity, or task-name heuristic.
            task_id = metadata["task_id"]
        else:
            task_id = next(
                (
                    value
                    for name, value in (request.get("headers") or {}).items()
                    if name.lower() == "x-fusion-task-id"
                ),
                None,
            )
        forwarded_metadata = {}
        if isinstance(task_id, str) and task_id:
            forwarded_metadata["task_id"] = task_id
        served_as = metadata.get("served_as")
        if isinstance(served_as, str):
            forwarded_metadata["served_as"] = served_as
        if not forwarded_metadata:
            return

        outgoing_metadata = outgoing.get("metadata")
        if outgoing_metadata is None:
            outgoing_metadata = {}
        if not isinstance(outgoing_metadata, dict):
            return

        # LiteLLM 1.93.0 OpenAI acompletion/async_streaming calls pre_call
        # synchronously with this same data dict, before SDK create(**data).
        # Do not move this to async_log_pre_api_call: that logging hook may
        # run after serialization. Copy metadata to avoid mutating shared data.
        outgoing["metadata"] = {**outgoing_metadata, **forwarded_metadata}

    async def async_post_call_streaming_iterator_hook(
        self, user_api_key_dict, response, request_data
    ):
        request = request_data.get("proxy_server_request", {})
        path = urlsplit(request.get("url", "")).path.rstrip("/")
        if path not in ("/messages", "/v1/messages"):
            async for chunk in response:
                yield chunk
            return

        iterator = response.__aiter__()
        pending = None
        saw_upstream_event = False
        try:
            while True:
                if pending is None:
                    pending = asyncio.ensure_future(iterator.__anext__())
                ready, _ = await asyncio.wait({pending}, timeout=15)
                if not ready:
                    if saw_upstream_event:
                        yield b'event: ping\ndata: {"type":"ping"}\n\n'
                    else:
                        yield b": keep-alive\n\n"
                    continue
                try:
                    chunk = pending.result()
                except StopAsyncIteration:
                    break
                pending = None
                if not saw_upstream_event:
                    frame = chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
                    saw_upstream_event = not isinstance(frame, str) or any(
                        line and not line.startswith(":") for line in map(str.strip, frame.splitlines())
                    )
                yield chunk
        finally:
            if pending is not None:
                if not pending.done():
                    pending.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await pending
            close = getattr(iterator, "aclose", None)
            if close is not None:
                await close()


proxy_handler_instance = AnthropicHeartbeat()
