"""Local profile/launcher checks: no model calls, server sockets or GPU use."""

import asyncio
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from randomized_trial.cpu_server import ACTORS, load_model_environment, main


ROOT = Path(__file__).resolve().parents[1]
BASELINE = json.loads((ROOT/'config/baseline.environment.template.json').read_text())


class RealModelProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='fusion-real-profile-')
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def profile(self, values):
        path = self.root/'profile.json'
        path.write_text(json.dumps(values))
        return path

    def test_only_urls_can_differ_and_omitted_values_stay_frozen(self):
        overrides = {f'{actor}_BASE_URL': f'http://127.0.0.1:{21000+i}/v1'
                     for i, actor in enumerate(ACTORS)}
        overrides['V0948_D12_MODEL'] = BASELINE['V0948_D12_MODEL']
        actual = load_model_environment(ROOT, self.profile(overrides))
        self.assertEqual(actual, {**BASELINE, **overrides})
        self.assertEqual(load_model_environment(ROOT, self.profile({})), BASELINE)

    def test_model_budget_mode_and_unknown_overrides_rejected(self):
        for values in ({'V0948_D12_MODEL': 'replacement-model'},
                       {'FUSION_MODEL_VARIANT': 'alternate_profile'},
                       {'V0948_ANALYST_DEADLINE_SECONDS': '600'},
                       {'FUSION_COLLABORATION_MODE': 'always'},
                       {'V01001_D12_MODEL': BASELINE['V0948_D12_MODEL']},
                       {'D12_BASE_URL': 123}, []):
            with self.subTest(values=values), self.assertRaises(ValueError):
                load_model_environment(ROOT, self.profile(values))

    def test_urls_reject_credentials_or_non_http_transport(self):
        for value in ('file:///tmp/model', 'http://', 'http://user:secret@host/v1',
                      'http://host/v1?token=secret', 'http://host/v1#fragment'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_model_environment(ROOT, self.profile({'D12_BASE_URL': value}))

    def args(self, output):
        assignment = self.root/'assignment.json'
        assignment.write_text('{}')
        clock = self.root/'clock.json'
        clock.write_text('{"deadline_monotonic": 123}')
        return ['--assignment', str(assignment), '--clock', str(clock),
                '--output', str(output), '--port', '21001']

    def test_real_opt_in_and_profile_required_together_before_any_output(self):
        for extra in (['--real-models'], ['--model-profile', str(self.profile({}))]):
            output = self.root/'absent'
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                main(self.args(output)+extra)
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())

    def test_invalid_profile_fails_before_environment_or_output_changes(self):
        output = self.root/'absent'
        before = dict(os.environ)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(self.args(output)+['--real-models', '--model-profile',
                                   str(self.profile({'V0948_D12_MODEL': 'wrong'}))])
        self.assertEqual(dict(os.environ), before)
        self.assertFalse(output.exists())

    def launch(self, real):
        output = self.root/('real' if real else 'cpu')
        private = SimpleNamespace(router=SimpleNamespace(lifespan_context=None))
        original = SimpleNamespace(aclose=AsyncMock())
        controller = SimpleNamespace(aclose=AsyncMock())
        factory = Mock(return_value=controller)
        stub = AsyncMock()
        build_stub = Mock(return_value=stub)
        uvicorn = SimpleNamespace(run=Mock())

        def configuration(_):
            return {'executor': {'model': os.environ['V0948_D12_MODEL'],
                                  'base_url': os.environ['D12_BASE_URL']},
                    'analysts': {actor: {'model': os.environ[f'V0948_{actor}_MODEL'],
                                         'base_url': os.environ[f'{actor}_BASE_URL']}
                                 for actor in ACTORS if actor != 'D12'}}

        modules = {'controlled_intervention.session': SimpleNamespace(export_configuration=configuration),
                   'controlled_intervention.native': SimpleNamespace(create_private_app=Mock(return_value=private)),
                   'randomized_trial.controller': SimpleNamespace(TrialController=factory),
                   'fusion_terminal_server_v01001': SimpleNamespace(orchestrator=original),
                   'uvicorn': uvicorn,
                   # A real launch must not even import this module.
                   'qualification.stub_gateway': None if real else SimpleNamespace(build_app=build_stub)}
        args = self.args(output)
        if real:
            args += ['--real-models', '--model-profile', str(self.profile({
                'D12_BASE_URL': 'http://models.invalid:19280/v1'}))]
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
                'V01001_D12_MODEL': 'stale-model', 'V01001_EXECUTOR_MAX_TOKENS': '1',
                'FUSION_REVIEW_CONFIG': '/not/the/frozen/profile'}, clear=True):
            main(args)
            environment = dict(os.environ)
        return SimpleNamespace(output=output, endpoint=json.loads((output/'endpoint.json').read_text()),
            private=private, original=original, controller=controller, factory=factory,
            stub=stub, build_stub=build_stub, uvicorn=uvicorn, environment=environment)

    def test_real_launch_never_imports_stubs_and_uses_frozen_aliases(self):
        result = self.launch(True)
        result.build_stub.assert_not_called()
        self.assertFalse((result.output/'stub').exists())
        self.assertIs(result.uvicorn.run.call_args.args[0], result.private)
        self.assertEqual(result.environment['V01001_D12_MODEL'], BASELINE['V0948_D12_MODEL'])
        self.assertEqual(result.environment['V01001_EXECUTOR_MAX_TOKENS'], BASELINE['V0948_EXECUTOR_MAX_TOKENS'])
        self.assertEqual(result.environment['FUSION_REVIEW_CONFIG'], str(ROOT/'proposal_review_profiles.json'))
        self.assertEqual(result.endpoint['model_transport'], 'real_http')
        self.assertEqual(result.endpoint['model_variant'], 'reference_baseline')
        self.assertFalse(result.endpoint['loaded_weight_identity_verified'])
        self.assertEqual(result.endpoint['configured_models']['D12']['base_url'], 'http://models.invalid:19280/v1')
        self.assertEqual(result.factory.call_args.kwargs['deadline_provider'](), 123)
        self.assertEqual((result.output/'endpoint.json').stat().st_mode & 0o777, 0o600)

    def test_cpu_default_preserves_stub_mount_and_original_endpoint_contract(self):
        result = self.launch(False)
        result.build_stub.assert_called_once_with(result.output/'stub', 21001, False)
        self.assertTrue((result.output/'stub').is_dir())
        self.assertEqual(set(result.endpoint), {'base_url', 'token', 'domain', 'real_llm'})
        self.assertEqual(result.endpoint['domain'], 'real_cli_cpu_stub_qualification')
        self.assertFalse(result.endpoint['real_llm'])
        self.assertEqual(result.environment['D12_BASE_URL'], 'http://127.0.0.1:21001/stub/D12/v1')
        # CPU behavior is inherited, including its existing env precedence.
        self.assertEqual(result.environment['V01001_D12_MODEL'], 'stale-model')
        app = result.uvicorn.run.call_args.args[0]
        scope = {'type': 'http', 'path': '/stub/D9/v1/chat/completions'}
        receive, send = AsyncMock(), AsyncMock()
        asyncio.run(app(scope, receive, send))
        result.stub.assert_awaited_once_with(scope, receive, send)

    def test_real_lifespan_closes_trial_and_original_orchestrators(self):
        result = self.launch(True)

        async def serve():
            async with result.private.router.lifespan_context(result.private):
                pass

        asyncio.run(serve())
        result.controller.aclose.assert_awaited_once()
        result.original.aclose.assert_awaited_once()


if __name__ == '__main__':
    unittest.main()
