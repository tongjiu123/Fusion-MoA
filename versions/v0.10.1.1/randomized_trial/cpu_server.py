"""Private Route A server; CPU stubs by default, explicit real transport opt-in."""
import argparse
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import secrets
from urllib.parse import urlsplit


ACTORS = ('D12', 'D16', 'D9', 'D13')
BASELINE = 'baseline.environment.template.json'


def load_model_environment(root, profile_path):
    """Only endpoints may differ from an explicitly selected frozen profile."""
    supplied = json.loads(profile_path.read_text())
    if not isinstance(supplied, dict):
        raise ValueError('model profile must be a JSON environment object')
    baseline = json.loads((root / 'config' / BASELINE).read_text())
    urls = {f'{actor}_BASE_URL' for actor in ACTORS}
    for key, value in supplied.items():
        if key not in baseline or not isinstance(value, str):
            raise ValueError(f'unsupported model profile field: {key}')
        if key not in urls and value != baseline[key]:
            raise ValueError(f'frozen model profile field cannot change: {key}')
        if key in urls:
            parsed = urlsplit(value)
            if (parsed.scheme not in ('http', 'https') or not parsed.hostname
                    or parsed.username is not None or parsed.password is not None
                    or parsed.query or parsed.fragment):
                raise ValueError(f'{key} must be an HTTP(S) API base URL without credentials')
    return {**baseline, **supplied}


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--assignment',type=Path,required=True)
    parser.add_argument('--clock',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('--real-models', action='store_true')
    parser.add_argument('--model-profile', type=Path)
    args=parser.parse_args(argv)
    if args.real_models != (args.model_profile is not None):
        parser.error('--real-models and --model-profile must be supplied together')
    root=Path(__file__).resolve().parents[1]
    if args.real_models:
        try:
            environment=load_model_environment(root, args.model_profile)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        # The entrypoint prefers V01001 aliases; keep inherited shell values
        # from silently replacing this experiment's frozen models or budgets.
        environment.update({key.replace('V0948_', 'V01001_', 1): value
                            for key, value in list(environment.items())
                            if key.startswith('V0948_')})
        environment.update(FUSION_SOLVER_CONFIG=str(root/'solver_profiles.json'),
                           FUSION_REVIEW_CONFIG=str(root/'proposal_review_profiles.json'))
        os.environ.update(environment)
    else:
        os.environ.update(json.loads((root / 'config' / BASELINE).read_text()))
        for actor in ACTORS:
            os.environ[f'{actor}_BASE_URL']=f'http://127.0.0.1:{args.port}/stub/{actor}/v1'
    args.output.mkdir(parents=True,exist_ok=False,mode=0o700)
    os.environ.update(FUSION_RUNS_DIR=str(args.output/'unused-base'),FUSION_COORDINATION_MODE='off')
    from controlled_intervention.session import export_configuration
    from controlled_intervention.native import create_private_app
    from randomized_trial.controller import TrialController
    import fusion_terminal_server_v01001 as entry
    import uvicorn
    if not args.real_models:
        from qualification.stub_gateway import build_app
        stub_dir=args.output/'stub'; stub_dir.mkdir()
        stub=build_app(stub_dir,args.port,False)
    assignment=json.loads(args.assignment.read_text())
    configuration=export_configuration(entry.orchestrator)
    controller=TrialController(configuration,assignment,
        args.output/'gateway.jsonl',args.output/'observations.jsonl',args.output/'control',
        deadline_provider=lambda:json.loads(args.clock.read_text())['deadline_monotonic'])
    token=secrets.token_urlsafe(32)
    private=create_private_app(controller,token)

    @asynccontextmanager
    async def lifecycle(_app):
        try:
            yield
        finally:
            await controller.aclose()
            await entry.orchestrator.aclose()
    private.router.lifespan_context=lifecycle

    class Combined:
        async def __call__(self,scope,receive,send):
            if scope['type']=='http' and scope['path'].startswith('/stub/'):
                return await stub(scope,receive,send)
            return await private(scope,receive,send)

    endpoint={'base_url':f'http://127.0.0.1:{args.port}/v1','token':token,
              'domain':'real_cli_cpu_stub_qualification','real_llm':False}
    if args.real_models:
        endpoint.update(domain='real_model_intervention', real_llm=True,
            model_variant=environment['FUSION_MODEL_VARIANT'],
            model_transport='real_http', configured_models={actor: {
                'model': binding['model'], 'base_url': binding['base_url']}
                for actor, binding in {'D12': configuration['executor'],
                                      **configuration['analysts']}.items()},
            loaded_weight_identity_verified=False,
            evidence={'model_calls_usage_time': 'observations.jsonl',
                      'requests_responses': 'control', 'consult_details': 'gateway.jsonl'})
    with (args.output/'endpoint.json').open('x') as handle:
        json.dump(endpoint,handle)
    (args.output/'endpoint.json').chmod(0o600)
    uvicorn.run(private if args.real_models else Combined(),host='127.0.0.1',port=args.port,
                access_log=False,log_level='warning')


if __name__=='__main__':
    main()
