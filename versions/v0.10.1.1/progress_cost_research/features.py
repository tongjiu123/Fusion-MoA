"""Numeric views of existing pre-decision observations; no new runtime logging."""
import json
import math

NUMERIC = (
    'tool_calls_observed', 'tool_results_observed', 'matched_tool_results',
    'prior_completed_requests', 'prior_collaboration_events', 'prior_model_errors',
    'prior_length_responses', 'prior_reported_completion_tokens', 'prior_calls_missing_usage',
    'context_content_chars', 'effective_message_count', 'auxiliary_budget_seconds',
    'remaining_event_seconds',
)
FLAGS = ('stall_observed', 'compact_reused')
FEATURE_NAMES = (*NUMERIC, *FLAGS, 'tool_continuation', 'history_linked',
                 'remaining_agent_seconds', 'visible_repeated_tool_calls',
                 'reported_tool_errors', 'tool_error_flags_missing')


def _numeric(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def from_decision_state(state, *, messages=None, remaining_agent_seconds=None):
    """Only supply messages visible BEFORE this decision; never append reviews.

    Exact repeated *completed* calls are a structural count, not a judgement
    that an action was wasteful. Only explicit tool is_error flags count as
    protocol-reported errors; stderr/words such as 'error' are not classified.
    """
    if hasattr(state, 'model_dump'):
        state = state.model_dump()
    if state.get('event_type') == 'decision_state':
        state = state['data']['features']
    features = {name:_numeric(state.get(name)) for name in NUMERIC}
    features.update({name:float(state[name]) if type(state.get(name)) is bool else None
                     for name in FLAGS})
    features['tool_continuation'] = (
        float(state['execution_phase'] == 'tool_continuation')
        if state.get('execution_phase') is not None else None)
    features['history_linked'] = (
        float(state['history_scope'] == 'process_local_completed_requests')
        if state.get('history_scope') is not None else None)
    budget = remaining_agent_seconds if remaining_agent_seconds is not None else state.get('remaining_task_budget_seconds')
    features['remaining_agent_seconds'] = _numeric(budget)
    features.update(visible_repeated_tool_calls=None, reported_tool_errors=None,
                    tool_error_flags_missing=None)
    if messages is None:
        return features
    calls, results = {}, {}
    for message in messages:
        if message.get('role') == 'assistant':
            for call in message.get('tool_calls') or []:
                if call.get('id'):
                    calls[call['id']] = call.get('function') or {}
        elif message.get('role') == 'tool' and message.get('tool_call_id'):
            results[message['tool_call_id']] = message
        # Existing native Claude wire records carry structured tool blocks.
        # Read their explicit flags/IDs, not error words in the content text.
        content = message.get('content')
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if message.get('role') == 'assistant' and block.get('type') == 'tool_use' and block.get('id'):
                calls[block['id']] = {'name':block.get('name'), 'arguments':block.get('input')}
            elif message.get('role') == 'user' and block.get('type') == 'tool_result' and block.get('tool_use_id'):
                results[block['tool_use_id']] = block
    seen, repeats, errors, missing = set(), 0, [], 0
    for identifier, result in results.items():
        flag = result.get('is_error')
        if type(flag) is bool:
            errors.append(flag)
        else:
            missing += 1
        function = calls.get(identifier)
        if not function or not function.get('name'):
            continue  # A Compact may omit the corresponding original call.
        arguments = function.get('arguments')
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        key = (function['name'], json.dumps(arguments, sort_keys=True, ensure_ascii=False))
        repeats += key in seen
        seen.add(key)
    features.update(visible_repeated_tool_calls=float(repeats),
                    reported_tool_errors=float(sum(errors)) if errors or not results else None,
                    tool_error_flags_missing=float(missing))
    return features
