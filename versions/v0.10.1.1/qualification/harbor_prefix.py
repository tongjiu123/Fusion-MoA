"""Invoke the installed Harbor ClaudeCode.run through an owned Docker sandbox.

This adapter changes only transport/environment access for CPU qualification;
the installed Harbor agent constructs its normal CLI command and environment.
Not Harbor jobs-resume, not a native checkpoint or an official leaderboard run.
"""
from __future__ import annotations
import argparse
import asyncio
import json
import os
from pathlib import Path


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--container', required=True)
    parser.add_argument('--instruction', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task-id', required=True)
    args = parser.parse_args()
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.models.agent.context import AgentContext
    from harbor.environments.base import ExecResult
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(ANTHROPIC_API_KEY='qualification-stub-only',
        ANTHROPIC_BASE_URL='http://127.0.0.1:19127',
        CLAUDE_CODE_MAX_OUTPUT_TOKENS='16384', CLAUDE_CODE_EFFORT_LEVEL='medium')

    class Environment:
        async def exec(self, command, *, env=None, cwd=None, user=None, timeout_sec=None, **kwargs):
            childenv = dict(env or {})
            childenv.update(ANTHROPIC_CUSTOM_HEADERS=f'X-Fusion-Task-Id: {args.task_id}',
                            DISABLE_AUTOUPDATER='1')
            path = args.output / ('command-%d.json' % len(list(args.output.glob('command-*.json'))))
            path.write_text(json.dumps({'command':command, 'env':childenv,
                'cwd':cwd, 'user':user}, indent=2))  # Contains only dummy auth.
            argv = ['docker','exec']
            if user:
                argv += ['-u', user]
            if cwd:
                argv += ['-w', cwd]
            for key, value in childenv.items():
                argv += ['-e', key+'='+value]
            argv += [args.container, 'bash','-c',command]
            proc = await asyncio.create_subprocess_exec(*argv,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec or 180)
            return ExecResult(return_code=proc.returncode, stdout=stdout.decode(), stderr=stderr.decode())

    agent = ClaudeCode(logs_dir=args.output/'agent', model_name='fusion-moa-v01001-general',
                       version='2.1.220', reasoning_effort='medium')
    await agent.run(args.instruction.read_text(), Environment(), AgentContext())


if __name__ == '__main__':
    asyncio.run(main())
