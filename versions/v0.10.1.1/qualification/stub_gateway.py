"""Run the unmodified Gateway against explicit CPU stubs; gate request two.

This is protocol qualification, NOT real-model interventional evidence. Start in
an isolated process with every actor endpoint redirected to this loopback app.
Raw bodies contain task content; keep the output directory private.
"""
from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import time
from fastapi import FastAPI, Request


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def build_app(output, port, gate, restore_state=None):
    from fastapi.responses import JSONResponse
    from v0948_next.request_controls import normalize_request_body
    from v0948_next.task_identity import resolve_task_identity
    from controlled_intervention.session import export_configuration, export_task_state, restore_task_state
    import fusion_terminal_server_v01001 as entry

    stubs = FastAPI()
    calls = []

    @stubs.post('/stub/{actor}/v1/chat/completions')
    async def response(actor: str, request: Request):
        body = await request.json()
        calls.append({'actor':actor, 'request':body})
        save(output / ('model-%03d.json' % len(calls)), calls[-1])
        text = json.dumps(body.get('messages', []), ensure_ascii=False)
        message = {'role':'assistant', 'content':''}
        finish = 'stop'
        if actor != 'D12':
            message['content'] = {'D16':'NO_CHANGE', 'D9':'NO_ALTERNATIVE',
                                  'D13':'STATE_OK'}[actor]
        elif '[MOA internal Current Action Memo' in text:
            message['content'] = ('NEXT ACTION: Continue the pending tool observation.\n'
                                  'VERIFIED STATE: Use only the supplied tool results.\n'
                                  'UNRESOLVED: The requested repository work remains.')
        elif body.get('tools'):
            seen = {call.get('id') for m in body['messages']
                    for call in (m.get('tool_calls') or [])}
            if 'call_b1_suffix' in seen:
                message.update(content='CPU protocol qualification complete; task not solved.',
                               reasoning_content='The controlled tool round trip has ended.')
            else:
                which = 'suffix' if 'call_b1_prefix' in seen else 'prefix'
                # A visible, exactly-once side effect, deliberately not a solution.
                command = ("python3 -c \"from pathlib import Path; "
                           f"p=Path('/tmp/fusion-b1-{which}'); "
                           "p.write_text(str(int(p.read_text())+1) if p.exists() else '1'); "
                           "print(p.read_text())\"; git status --porcelain")
                message.update(reasoning_content='Run the controlled observation once.',
                    tool_calls=[{'id':f'call_b1_{which}', 'type':'function', 'function':{
                        'name':'Bash', 'arguments':json.dumps({'command':command,
                            'description':'Observe the qualification state', 'timeout':10000})}}])
                finish = 'tool_calls'
        else:
            message['content'] = 'CPU qualification.'
        return JSONResponse({'id':'chatcmpl-b1-%d' % len(calls),
            'object':'chat.completion', 'created':int(time.time()), 'model':body['model'],
            'choices':[{'index':0, 'message':message, 'finish_reason':finish}],
            # Stub counts are intentionally absent; no fabricated real-model cost.
        })

    class Capture:
        def __init__(self):
            self.count = 0

        async def __call__(self, scope, receive, send):
            if scope['type'] == 'http' and scope['path'].startswith('/stub/'):
                return await stubs(scope, receive, send)
            if (scope['type'] != 'http' or scope['path'] != '/v1/chat/completions'
                    or scope['method'] != 'POST'):
                return await entry.app(scope, receive, send)
            chunks = []
            more = True
            while more:
                event = await receive()
                if event['type'] == 'http.disconnect':
                    return
                chunks.append(event.get('body', b''))
                more = event.get('more_body', False)
            raw = b''.join(chunks)
            body = json.loads(raw)
            self.count += 1
            index = self.count
            save(output / ('gateway-%03d-raw.json' % index), body)
            normalized = normalize_request_body(deepcopy(body))
            save(output / ('gateway-%03d-effective.json' % index), normalized)
            identity = resolve_task_identity(normalized['messages'], normalized.get('metadata'))
            if index == 1 and restore_state is not None:
                restore_task_state(entry.orchestrator, restore_state, identity)
            save(output / ('gateway-%03d-state-before.json' % index),
                 export_task_state(entry.orchestrator, identity))
            if gate and index == 2:
                save(output / 'configuration.json', export_configuration(entry.orchestrator))
                save(output / 'boundary.json', {'external_request_index':2,
                    'received_before_orchestrator_dispatch':True,
                    'evidence_domain':'real_cli_cpu_stub_qualification',
                    'real_llm':False})
                # Do not return a fake error/response: it would alter the saved
                # native session. The caller pauses the container at this gate.
                await asyncio.Event().wait()
            served = False

            async def replay():
                nonlocal served
                if not served:
                    served = True
                    return {'type':'http.request', 'body':raw, 'more_body':False}
                return await receive()

            return await entry.app(scope, replay, send)

    return Capture()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--no-gate', action='store_true')
    parser.add_argument('--restore-state', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    root = Path(__file__).resolve().parents[1]
    profile = json.loads((root/'config/baseline.environment.template.json').read_text())
    os.environ.update(profile)
    for actor in ('D12','D16','D9','D13'):
        os.environ[f'{actor}_BASE_URL'] = f'http://127.0.0.1:{args.port}/stub/{actor}/v1'
    os.environ.update(FUSION_RUNS_DIR=str(args.output/'gateway-runs'),
                      FUSION_COORDINATION_MODE='off')
    import uvicorn
    state = json.loads(args.restore_state.read_text()) if args.restore_state else None
    uvicorn.run(build_app(args.output, args.port, not args.no_gate, state),
                host='127.0.0.1', port=args.port, access_log=False, log_level='warning')


if __name__ == '__main__':
    main()
