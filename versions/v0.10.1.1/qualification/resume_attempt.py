"""One explicit native resume diagnostic from the already-captured CPU state.

Does not re-run the task prefix or assign an intervention. All results remain
qualification-only. Optional new prompt is a negative control, not valid resume.
"""
import argparse
import json
from pathlib import Path
import subprocess

from qualification.docker_sandbox import OwnedDocker
from qualification.native_probe import services, save, inspect_files
from qualification.stdio_relay import DockerRelay
from qualification.request_compare import compare_requests


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--resume-interrupted',action='store_true')
    parser.add_argument('--prompt',default=None)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    snapshot=json.loads((args.capture/'snapshot.json').read_text())
    before=json.loads((args.capture/'prefix/filesystem.json').read_text())
    docker=OwnedDocker(snapshot['run_id'])
    container=docker.restore(snapshot,'resume-'+args.output.name)
    try:
        records=sorted((args.capture/'prefix/harbor').glob('command-*.json'))
        env=json.loads(records[-1].read_text())['env']
        if args.resume_interrupted:
            env['CLAUDE_CODE_RESUME_INTERRUPTED_TURN']='1'
        session=next(p for p in before['sessions'] if '/subagents/' not in p)
        root=Path(__file__).resolve().parents[1]
        with services(root,args.runtime,args.output,gate=False,
                      state=args.capture/'prefix/wire/gateway-002-state-before.json') as url:
            with DockerRelay(container,'/tmp/fusion-b1-relay.py',url,args.output/'anthropic'):
                command=['docker','exec']
                for k,v in env.items():
                    command+=['-e',k+'='+v]
                command += [container,'claude','--verbose','--output-format=stream-json',
                    '--permission-mode=bypassPermissions','--effort','medium','--print',
                    '--resume',Path(session).stem]
                if args.prompt is not None:
                    command += ['--',args.prompt]
                try:
                    result=subprocess.run(command,capture_output=True,text=True,timeout=60)
                    (args.output/'stdout.txt').write_text(result.stdout)
                    (args.output/'stderr.txt').write_text(result.stderr)
                    code=result.returncode
                except subprocess.TimeoutExpired as exc:
                    (args.output/'stdout.txt').write_bytes(exc.stdout or b'')
                    (args.output/'stderr.txt').write_bytes(exc.stderr or b'')
                    code=None
                report={'exit_code':code,'new_user_prompt_added':args.prompt is not None,
                    'resume_interrupted_env':args.resume_interrupted,'real_llm':False}
                current=args.output/'wire/gateway-001-raw.json'
                if current.exists():
                    report['openai_request_comparison']=compare_requests(
                        json.loads((args.capture/'prefix/wire/gateway-002-raw.json').read_text()),
                        json.loads(current.read_text()),protocol='openai_chat')
                    original=args.capture/'prefix/anthropic/anthropic-request-0002.json'
                    recovered=args.output/'anthropic/anthropic-request-0001.json'
                    if original.exists() and recovered.exists():
                        report['anthropic_request_comparison']=compare_requests(
                            json.loads(original.read_text()),json.loads(recovered.read_text()),
                            protocol='anthropic',captured_ref=str(original),recovered_ref=str(recovered))
                else:
                    report['qualification']='no_next_model_request'
                save(args.output/'result.json',report)
                save(args.output/'filesystem-after.json',inspect_files(docker,container))
    finally:
        docker.cleanup(container)


if __name__=='__main__':
    main()
