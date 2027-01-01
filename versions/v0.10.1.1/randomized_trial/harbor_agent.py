"""Run installed stock Harbor ClaudeCode from a fresh task, never --resume.

Environment.exec uses the owned container. The parent owns the one whole-Agent
deadline and stops this container if timed out; this process never resets it at
the experimental request. No replacement tool loop lives in this module.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path


async def main():
    parser=argparse.ArgumentParser()
    for name in ('assignment','instruction','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--container',required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    assigned=json.loads(args.assignment.read_text())
    from harbor.agents.installed.claude_code import ClaudeCode
    from harbor.models.agent.context import AgentContext
    from harbor.environments.base import ExecResult
    os.environ.update(ANTHROPIC_API_KEY='qualification-stub-only',
        ANTHROPIC_BASE_URL='http://127.0.0.1:19127',CLAUDE_CODE_MAX_OUTPUT_TOKENS='16384',
        CLAUDE_CODE_EFFORT_LEVEL='medium')
    class Environment:
        async def exec(self,command,*,env=None,cwd=None,user=None,**kwargs):
            childenv=dict(env or {})
            childenv['ANTHROPIC_CUSTOM_HEADERS']='\n'.join(
                'X-Fusion-'+key.replace('_','-')+': '+assigned[key]
                for key in ('task_id','run_id','trial_id','attempt_id'))
            childenv['DISABLE_AUTOUPDATER']='1'
            record={'command':command,'env':childenv,'cwd':cwd,'user':user}
            with (args.output/('command-%d.json'%len(list(args.output.glob('command-*.json'))))).open('x') as f:
                json.dump(record,f,indent=2)
            argv=['docker','exec']
            if cwd: argv+=['-w',cwd]
            if user: argv+=['-u',user]
            for key,value in childenv.items(): argv+=['-e',key+'='+value]
            argv += [args.container,'bash','-c',command]
            process=await asyncio.create_subprocess_exec(*argv,
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            out,err=await process.communicate()
            return ExecResult(return_code=process.returncode,stdout=out.decode(),stderr=err.decode())
    agent=ClaudeCode(logs_dir=args.output/'agent',model_name='fusion-moa-v01001-general',
                     version='2.1.220',reasoning_effort='medium')
    context=AgentContext()
    await agent.run(args.instruction.read_text(),Environment(),context)
    with (args.output/'context.json').open('x') as handle:
        json.dump(context.model_dump(mode='json'),handle,indent=2)


if __name__=='__main__':
    asyncio.run(main())
