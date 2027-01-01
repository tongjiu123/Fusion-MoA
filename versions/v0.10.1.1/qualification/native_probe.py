"""CPU-only real Claude/Harbor request-boundary recovery experiment on the control host.

Runs only cached software, stub model endpoints and this run's labelled Docker
containers. No GPU/PBS/production changes. Output is private qualification data,
never eligible real-model intervention training data. Output directories are new.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import time
from urllib.request import urlopen
from uuid import uuid4

from qualification.docker_sandbox import OwnedDocker
from qualification.stdio_relay import DockerRelay
from qualification.request_compare import compare_requests


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def cmd(argv, *, timeout=60):
    return subprocess.run(list(map(str, argv)), capture_output=True, text=True, timeout=timeout, check=True)


def port():
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        return s.getsockname()[1]


def wait_path(path, process=None, timeout=90):
    until = time.monotonic()+timeout
    while time.monotonic()<until:
        if path.exists():
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'process stopped before {path.name}; see owned log')
        time.sleep(.15)
    raise TimeoutError(f'waiting for {path.name}')


@contextmanager
def process(argv, log, env=None):
    with log.open('x') as handle:
        proc = subprocess.Popen(list(map(str, argv)), stdout=handle, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
        try:
            yield proc
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


@contextmanager
def services(root, runtime, out, *, gate, state=None):
    gwport, bridgeport = port(), port()
    command = [runtime/'venv-gateway/bin/python', '-m','qualification.stub_gateway',
               '--output',out/'wire','--port',gwport]
    if not gate:
        command += ['--no-gate']
    if state:
        command += ['--restore-state',state]
    env = {k:v for k,v in os.environ.items() if k in ('PATH','LANG','HOME')}
    env['PYTHONPATH'] = str(root)
    with process(command, out/'gateway.log', env) as gw:
        until = time.monotonic()+30
        while True:
            try:
                with urlopen(f'http://127.0.0.1:{gwport}/health',timeout=1) as r:
                    if r.status == 200:
                        break
            except OSError:
                if time.monotonic()>until or gw.poll() is not None:
                    raise RuntimeError('qualification Gateway startup failed')
                time.sleep(.2)
        text = (root/'adapters/claude_bridge/litellm.yaml').read_text()
        for name in ('callback.py','stream_compat.py'):
            shutil.copy2(root/'adapters/claude_bridge'/name,out/name)
        (out/'bridge.yaml').write_text(text.replace('127.0.0.1:19125',f'127.0.0.1:{gwport}'))
        env.update(PYTHONPATH=str(root/'adapters/claude_bridge'),FUSION_TERMINAL_COMPAT='1')
        with process([runtime/'venv-bridge/bin/litellm', '--config',out/'bridge.yaml',
                      '--host','127.0.0.1','--port',bridgeport],out/'bridge.log',env) as bridge:
            until = time.monotonic()+30
            while True:
                try:
                    with socket.create_connection(('127.0.0.1',bridgeport),timeout=1):
                        break
                except OSError:
                    if time.monotonic()>until or bridge.poll() is not None:
                        raise RuntimeError('qualification LiteLLM startup failed')
                    time.sleep(.2)
            yield f'http://127.0.0.1:{bridgeport}'


def inspect_files(docker, container, repository=None):
    script = """import json, pathlib, subprocess, os, sys
paths=['/tmp/fusion-b1-prefix','/tmp/fusion-b1-suffix','/tmp/fusion-b1-fixture','/tmp/fusion-b1-link']
data={}
for name in paths:
 p=pathlib.Path(name)
 if p.exists():
  s=p.lstat(); data[name]={'content':p.read_text(),'mode':s.st_mode,'uid':s.st_uid,'gid':s.st_gid,'link':os.readlink(p) if p.is_symlink() else None}
if len(sys.argv)>1 and sys.argv[1]=='--no-git':
 data.update(head=None,git_status=None,git_diff=None,git_record='not_applicable')
else:
 git=['git']+(['-C',sys.argv[1]] if len(sys.argv)>1 else [])
 data['head']=subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()
 data['git_status']=subprocess.check_output(git+['status','--porcelain'],text=True)
 data['git_diff']=subprocess.check_output(git+['diff','--binary'],text=True)
data['sessions']=[str(p) for p in pathlib.Path('/logs/agent/sessions/projects').rglob('*.jsonl')]
print(json.dumps(data))
"""
    git_args = ['--no-git'] if repository is False else ([repository] if repository else [])
    result = docker.exec(container,['/opt/fusion-harness-python/launch-python','-c',script]+git_args)
    if result.returncode:
        raise RuntimeError(result.stderr or result.stdout or f'Git observation helper exit {result.returncode}')
    return json.loads(result.stdout)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--runtime',type=Path,required=True)
    parser.add_argument('--task',type=Path,required=True)
    parser.add_argument('--image',default='fusion-tb21/sanitize-git-repo:local')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    root=Path(__file__).resolve().parents[1]
    run_id=uuid4()
    task_id=str(uuid4())
    docker=OwnedDocker(run_id)
    save(args.output/'registration.json',{'run_id':str(run_id),'task_id':task_id,
        'task':'sanitize-git-repo','external_request_index':2,'domain':'real_cli_cpu_stub_qualification',
        'real_llm':False,'gpu_pilot':False,'native_probe':'resume_without_new_user_prompt',
        'four_sandbox_clones':True,'official_score_is_not_capability_evidence':True})
    try:
        source=docker.create(args.image,'source',config={'Entrypoint':['sleep'],
            'Cmd':['infinity'],'Hostname':'fusion-b1-sandbox'},limits={'Memory':2147483648,'NanoCpus':1000000000})
        save(args.output/'source-inspect.json',docker.inspect(source))
        setup=docker.exec(source,['bash','-c',
            'mkdir -p /logs/agent /logs/verifier; printf fixture > /tmp/fusion-b1-fixture; '
            'chmod 640 /tmp/fusion-b1-fixture; ln -s /tmp/fusion-b1-fixture /tmp/fusion-b1-link'])
        if setup.returncode:
            raise RuntimeError(setup.stderr)
        cmd(['docker','cp',root/'qualification/stdio_relay.py',source+':/tmp/fusion-b1-relay.py'])
        prefix=args.output/'prefix'; prefix.mkdir()
        with services(root,args.runtime,prefix,gate=True) as bridge_url:
            with DockerRelay(source,'/tmp/fusion-b1-relay.py',bridge_url,prefix/'anthropic',request_timeout=180):
                command=[args.runtime/'venv-harbor/bin/python','-m','qualification.harbor_prefix',
                    '--container',source,'--instruction',args.task/'instruction.md',
                    '--output',prefix/'harbor','--task-id',task_id]
                with process(command,prefix/'harbor.log') as agent:
                    wait_path(prefix/'wire/boundary.json',agent)
                    before=inspect_files(docker,source)
                    save(prefix/'filesystem.json',before)
                    if before['/tmp/fusion-b1-prefix']['content']!='1' or not before['sessions']:
                        raise RuntimeError('prefix side effect/session not persisted at boundary')
                    cmd(['docker','cp',source+':/logs/agent/sessions',str(prefix/'sessions')])
                    cmd(['docker','cp',source+':/logs/agent/claude-code.txt',str(prefix/'claude-code.txt')])
                    inventory=docker.processes(source)
                    allowed=[]
                    for row in inventory:
                        argv=row['args']
                        if argv=='sleep infinity':
                            role='idle_init'
                        elif 'fusion-b1-relay.py --child' in argv:
                            role='qualification_transport'
                        elif ('claude' in argv or argv.startswith('tee /logs/agent/')
                              or argv.startswith('/bin/bash -c ')):
                            role='native_harness_waiting'
                        else:
                            raise RuntimeError(f'unclassified live process at boundary: {argv}')
                        item={**row,'role':role}
                        if role=='qualification_transport':
                            item['transport_scope']='stdio_loopback_only'
                        allowed.append(item)
                    snapshot=docker.capture(source,'fusion-b1-snapshot:'+run_id.hex,{
                        'pending_tool_operations':0,'request_boundary_pending':True,
                        'active_servers':[],'external_side_effects':[],
                        'transport_scope':'stdio_loopback_only',
                        'native_session_persisted':True,'allowed_processes':allowed})
                    save(args.output/'snapshot.json',snapshot)
                    # Source cannot continue after capture: only this owned
                    # container is stopped; preserve its committed image.
                    cmd(['docker','stop','-t','1',source])
        branches=[]
        for i in range(4):
            container=docker.restore(snapshot,f'branch-{i}')
            observed=inspect_files(docker,container)
            save(args.output/f'branch-{i}-filesystem-before.json',observed)
            branches.append(container)
            if observed != before:
                raise RuntimeError('sandbox contents differ before native resume')
        # One clone writes a marker; the other three must not see it.
        docker.exec(branches[0],['python3','-c',"from pathlib import Path; Path('/tmp/fusion-branch-0-only').write_text('owned')"])
        isolation=[docker.exec(c,['test','-e','/tmp/fusion-branch-0-only']).returncode for c in branches]
        save(args.output/'sandbox-summary.json',{'four_equivalent_filesystems':True,
            'isolated_marker_exit_codes':isolation,'network':'none','mounts':[],
            'process_memory_restored':False,'snapshot_image_retained':snapshot['image_id']})
        # Native qualification first; no interventions are dispatched until the
        # exact request check passes. A failed native resume is evidence, not FAIL reward.
        branch=args.output/'native-resume'; branch.mkdir()
        command_records=sorted((prefix/'harbor').glob('command-*.json'))
        env=json.loads(command_records[-1].read_text())['env']
        sessions=before['sessions']; main_session=next(p for p in sessions if '/subagents/' not in p)
        with services(root,args.runtime,branch,gate=False,
                      state=prefix/'wire/gateway-002-state-before.json') as bridge_url:
            with DockerRelay(branches[0],'/tmp/fusion-b1-relay.py',bridge_url,branch/'anthropic',request_timeout=60):
                argv=['docker','exec']
                for k,v in env.items():
                    argv+=['-e',k+'='+v]
                argv += [branches[0],'claude','--verbose','--output-format=stream-json',
                         '--permission-mode=bypassPermissions','--effort','medium','--print',
                         '--resume',Path(main_session).stem]
                started=time.monotonic()
                try:
                    result=subprocess.run(argv,capture_output=True,text=True,timeout=60)
                    (branch/'stdout.txt').write_text(result.stdout)
                    (branch/'stderr.txt').write_text(result.stderr)
                    exit_code=result.returncode
                except subprocess.TimeoutExpired as exc:
                    (branch/'stdout.txt').write_bytes(exc.stdout or b'')
                    (branch/'stderr.txt').write_bytes(exc.stderr or b'')
                    exit_code=None
                report={'exit_code':exit_code,'elapsed_seconds':time.monotonic()-started,
                        'new_user_prompt_added':False}
                request_file=branch/'wire/gateway-001-raw.json'
                if request_file.exists():
                    report['openai_request_comparison']=compare_requests(
                        json.loads((prefix/'wire/gateway-002-raw.json').read_text()),
                        json.loads(request_file.read_text()),protocol='openai_chat')
                else:
                    report['qualification']='no_next_model_request'
                save(branch/'result.json',report)
        save(args.output/'native-summary.json',report)
        save(args.output/'source-version.json',{'claude':docker.exec(branches[1],['claude','--version']).stdout,
            'harbor':cmd([args.runtime/'venv-harbor/bin/harbor','--version']).stdout})
    finally:
        docker.cleanup()


if __name__=='__main__':
    main()
