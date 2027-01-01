"""Four fresh native Claude/Harbor trials with a private randomized controller.

Defaults to CPU stubs. Real endpoints require --execute-pilot --model-profile.
Never starts model services or submits PBS. No snapshots or resumed sessions.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

from qualification.docker_sandbox import OwnedDocker
from qualification.native_probe import port, process, save, cmd, wait_path, inspect_files
from qualification.stdio_relay import DockerRelay
from qualification.official_verifier import run_official_verifier
from controlled_intervention.runner import observed_resources
from randomized_trial.protocol import register, summarize, phase_costs


@contextmanager
def services(root,runtime,directory,assignment_file,clock,*,model_profile=None):
    gwport,bridgeport=port(),port()
    env={k:v for k,v in os.environ.items() if k in ('HOME','PATH','LANG')}
    env['PYTHONPATH']=str(root)
    argv=[runtime/'venv-gateway/bin/python','-m','randomized_trial.cpu_server',
        '--assignment',assignment_file,'--clock',clock,'--output',directory/'service','--port',gwport]
    if model_profile is not None:
        argv+=['--real-models','--model-profile',model_profile]
    with process(argv,directory/'gateway.log',env) as gateway:
        wait_path(directory/'service/endpoint.json',gateway,30)
        endpoint=json.loads((directory/'service/endpoint.json').read_text())
        text=(root/'adapters/claude_bridge/litellm.yaml').read_text()
        text=text.replace('http://127.0.0.1:19125/v1',endpoint['base_url'])
        text=text.replace('local-gateway-placeholder',endpoint['token'])
        (directory/'bridge.yaml').write_text(text)
        (directory/'bridge.yaml').chmod(0o600)
        for name in ('callback.py','stream_compat.py'):
            shutil.copy2(root/'adapters/claude_bridge'/name,directory/name)
        env.update(PYTHONPATH=str(root/'adapters/claude_bridge'),FUSION_TERMINAL_COMPAT='1')
        with process([runtime/'venv-bridge/bin/litellm','--config',directory/'bridge.yaml',
                      '--host','127.0.0.1','--port',bridgeport],directory/'bridge.log',env) as bridge:
            until=time.monotonic()+30
            while True:
                try:
                    with socket.create_connection(('127.0.0.1',bridgeport),timeout=1): break
                except OSError:
                    if time.monotonic()>until or bridge.poll() is not None:
                        raise RuntimeError('isolated bridge did not start')
                    time.sleep(.1)
            yield f'http://127.0.0.1:{bridgeport}'


def agent_terminal(log, *, real_models=False):
    events=[]
    if log.exists():
        for line in log.read_text().splitlines():
            try: value=json.loads(line)
            except ValueError: continue
            if isinstance(value,dict): events.append(value)
    result=next((e for e in reversed(events) if e.get('type')=='result'),None)
    init=next((e for e in events if e.get('type')=='system' and e.get('subtype')=='init'),{})
    return {'result_present':result is not None,
        'subtype':result.get('subtype') if result else None,
        'is_error':result.get('is_error') if result else None,
        'claude_code_version':init.get('claude_code_version'),
        'usage_is_stub_not_real_model_cost':not real_models}


@contextmanager
def task_network(docker, container, *, internet):
    """Enable original task egress only on this owned container; no host network.

    The existing file-only qualification/verifier helper expects network=none.
    Restore that mode after the Agent exits, without changing task files/process
    history or any daemon/firewall settings. The Verifier enables its own egress.
    """
    before=docker.inspect(container)
    docker._isolated(before)
    if set(before.get('NetworkSettings',{}).get('Networks',{}))!={'none'}:
        raise ValueError('unexpected networks on owned task container')
    detached=False
    try:
        if internet:
            docker._call('network','disconnect','none',container)
            detached=True
            docker._call('network','connect','bridge',container)
            current=docker.inspect(container)
            if set(current.get('NetworkSettings',{}).get('Networks',{}))!={'bridge'}:
                raise ValueError('original task bridge network not established')
        yield docker.inspect(container)
    finally:
        if detached:
            networks=docker.inspect(container).get('NetworkSettings',{}).get('Networks',{})
            if 'bridge' in networks: docker._call('network','disconnect','bridge',container)
            networks=docker.inspect(container).get('NetworkSettings',{}).get('Networks',{})
            if 'none' not in networks: docker._call('network','connect','none',container)
            if set(docker.inspect(container).get('NetworkSettings',{}).get('Networks',{}))!={'none'}:
                raise RuntimeError('owned task network restoration failed')


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser()
    for name in ('output','runtime','task'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=root/'config/m2b1-route-a.preregistered.template.json')
    parser.add_argument('--image',default='fusion-tb21/sanitize-git-repo:local')
    parser.add_argument('--model-profile',type=Path,help='Frozen model environment profile with actual endpoints')
    parser.add_argument('--execute-pilot',action='store_true',help='Explicitly launch authorized real-model trials')
    parser.add_argument('--task-network',choices=['none','bridge'],default=None,
                        help='CPU fixture defaults none; real trial must honor task allow_internet')
    parser.add_argument('--record-repository',help='Git directory for before/after records only; does not change Agent cwd')
    parser.add_argument('--skip-git-record',action='store_true',help='No Git metadata for non-Git tasks; Agent cwd and tool loop unchanged')
    args=parser.parse_args()
    if bool(args.model_profile) != args.execute_pilot:
        parser.error('real trials require BOTH --execute-pilot and --model-profile')
    spec=json.loads(args.protocol.read_text())
    # Reuse the task's original limits, not historic x3/x5 experiment overrides.
    import tomllib
    task_spec=tomllib.loads((args.task/'task.toml').read_text())
    if (task_spec['agent']['timeout_sec']!=spec['agent_seconds'] or
        task_spec['verifier']['timeout_sec']!=spec['verifier_seconds']):
        raise ValueError('preregistered limits differ from original task')
    original_internet=task_spec['environment'].get('allow_internet',True)
    internet=original_internet if args.execute_pilot else args.task_network=='bridge'
    if args.execute_pilot and args.task_network is not None and (args.task_network=='bridge')!=original_internet:
        parser.error('real trial network must match original task allow_internet')
    if args.model_profile is not None:
        # Validate prior to creating any trial or issuing model requests.
        from randomized_trial.cpu_server import load_model_environment
        load_model_environment(root,args.model_profile)
    args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    registration=register(spec,domain='real_model_intervention' if args.execute_pilot else 'real_cli_cpu_stub_qualification',
                          execute_pilot=args.execute_pilot)
    registration['task_network']='bridge' if internet else 'none'
    if args.model_profile is not None:
        save(args.output/'model-profile.json',json.loads(args.model_profile.read_text()))
    save(args.output/'registration.json',registration)
    save(args.output/'task-config.json',task_spec)
    docker=OwnedDocker(registration['run_id'])
    outcomes=[]
    for assigned in registration['attempts']:
        directory=args.output/assigned['action']; directory.mkdir(mode=0o700)
        save(directory/'assignment.json',assigned)
        summary={'assignment':assigned,'agent_status':'not_started','reward':None,
            'domain':registration['domain'],'real_llm':registration['real_llm'],'training_eligible':False,
            'model_tokens':None,'gpu_seconds':None}
        container=None
        try:
            container=docker.create(args.image,'trial-'+str(assigned['order_index']),
                config={'Entrypoint':['sleep'],'Cmd':['infinity'],'Hostname':'fusion-route-a'},
                limits={'Memory':2147483648,'NanoCpus':1000000000})
            save(directory/'container-before.json',docker.inspect(container))
            setup=docker.exec(container,['bash','-c','mkdir -p /logs/agent /logs/verifier'])
            if setup.returncode: raise RuntimeError(setup.stderr)
            cmd(['docker','cp',args.runtime/'harness-python',container+':/opt/fusion-harness-python'])
            before=inspect_files(docker,container,False if args.skip_git_record else args.record_repository)
            if '/tmp/fusion-b1-prefix' in before or before['sessions']:
                raise ValueError('trial did not start from a fresh environment')
            save(directory/'filesystem-before.json',before)
            cmd(['docker','cp',root/'qualification/stdio_relay.py',container+':/tmp/fusion-route-a-relay.py'])
            clock=directory/'agent-clock.json'
            with services(root,args.runtime,directory,directory/'assignment.json',clock,
                          model_profile=args.model_profile) as bridge_url:
                with task_network(docker,container,internet=internet) as network, DockerRelay(container,'/tmp/fusion-route-a-relay.py',bridge_url,
                                 directory/'anthropic',request_timeout=spec['agent_seconds']+5):
                    save(directory/'agent-network.json',{'network_mode':network['HostConfig']['NetworkMode'],
                         'attached_networks':list(network['NetworkSettings']['Networks']),
                         'original_allow_internet':original_internet,'real_models':args.execute_pilot})
                    started=time.monotonic()
                    save(clock,{'started_monotonic':started,
                        'deadline_monotonic':started+spec['agent_seconds'],
                        'agent_seconds':spec['agent_seconds'],'scope':'whole_native_agent_including_memo'})
                    argv=[args.runtime/'venv-harbor/bin/python','-m','randomized_trial.harbor_agent',
                        '--container',container,'--assignment',directory/'assignment.json',
                        '--instruction',args.task/'instruction.md','--output',directory/'harbor']
                    with process(argv,directory/'harbor.log') as agent:
                        try:
                            code=agent.wait(timeout=max(.001,started+spec['agent_seconds']-time.monotonic()))
                            summary.update(agent_status='completed' if code==0 else 'agent_error',agent_exit_code=code)
                        except subprocess.TimeoutExpired:
                            summary.update(agent_status='timeout',agent_exit_code=None)
                            # docker exec transport termination alone is insufficient.
                            cmd(['docker','stop','-t','1',container])
                            cmd(['docker','start',container])
                    summary['agent_wall_seconds']=time.monotonic()-started
                    cmd(['docker','cp',container+':/logs/agent/.',str(directory/'agent-raw')])
                    summary['native_terminal']=agent_terminal(directory/'agent-raw/claude-code.txt',real_models=args.execute_pilot)
                    if summary['agent_status']=='completed' and (
                        not summary['native_terminal']['result_present'] or summary['native_terminal']['is_error'] is not False):
                        summary['agent_status']='terminal_protocol_error'
            receipt=directory/'service/control/controller-receipts.jsonl'
            summary['controller']=json.loads(receipt.read_text().splitlines()[-1]) if receipt.exists() else None
            summary['resources']=observed_resources(directory/'service/observations.jsonl')
            summary['model_tokens']=(summary['resources']['reported_completion_tokens']
                if summary['resources']['calls_missing_usage']==0 else None)
            if summary['controller'] is not None:
                events=[json.loads(line) for line in (directory/'service/observations.jsonl').read_text().splitlines()]
                summary['phase_costs']=phase_costs(summary['controller'],events)
            save(directory/'filesystem-after.json',inspect_files(docker,container,False if args.skip_git_record else args.record_repository))
            summary['official_verifier']=run_official_verifier(docker,container,args.task,
                directory/'verifier',spec['verifier_seconds'],dependencies=args.runtime/'verifier-deps')
            summary['reward']=summary['official_verifier']['reward']
        except Exception as exc:
            summary.update(agent_status='infrastructure_error',error_type=type(exc).__name__,error=str(exc))
        finally:
            if container is not None: docker.cleanup(container)
            save(directory/'result.json',summary)
            outcomes.append(summary)
    save(args.output/'summary.json',summarize(registration,outcomes))


if __name__=='__main__':
    main()
