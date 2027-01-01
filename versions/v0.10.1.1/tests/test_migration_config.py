"""Release identity/configuration checks; no model requests or server processes."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
import asyncio, json, os, tempfile
from unittest.mock import patch
from run_profile import load_profile
with tempfile.TemporaryDirectory() as tmp:
    os.environ['FUSION_TRACE_PATH'] = tmp + '/trace.jsonl'
    os.environ['FUSION_PORT'] = '19999'
    load_profile(__import__('pathlib').Path('config/baseline.environment.template.json'))
    import fusion_terminal_server_v01001 as server
    versions = {}
    for env in ({'V01001_TEST': 'new', 'V0948_TEST': 'parent'},
                {'V0948_TEST': 'parent', 'V0944_TEST': 'old'},
                {'V0947_TEST': 'seven'}, {'V0946_TEST': 'six'},
                {'V0945_TEST': 'five'}, {'V0944_TEST': 'four'}, {}):
        with patch.dict(os.environ, env, clear=True):
            versions[str(len(versions))] = server._version_env('V0944_TEST', 'fallback')
    orch = server.orchestrator
    print(json.dumps({'health': server.health(), 'aliases': server.MODEL_POLICIES,
      'endpoints': {'D12': vars(orch.executor), **{a: vars(v) for a,v in orch.analysts.items()}},
      'version_env': versions, 'run_dir': str(server.RUNS_DIR),
      'runtime_file': __import__('v0948_next').__file__}))
    asyncio.run(orch.client.aclose())
'''


class MigrationConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('FUSION_', 'V094', 'V01001_', 'D12_', 'D16_', 'D9_', 'D13_'))}
        result = subprocess.run([sys.executable, '-B', '-c', PROBE], cwd=ROOT,
                                env=env, capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.report = json.loads(result.stdout)

    def test_new_identity_is_honest_about_milestone(self):
        health = self.report['health']
        self.assertEqual(health['version'], 'v0.10.1.1')
        self.assertEqual(health['parent_version'], 'v0.10.0.1')
        self.assertEqual(health['release_status'], 'research_v01011_p0_expert_context_views')
        self.assertIn('no_learned_policy', health['research_algorithms'])
        self.assertEqual(health['expert_context']['view'], 'candidate_packet')
        self.assertFalse(health['expert_context']['capture'])
        self.assertEqual(health['coordination_observation']['mode'], 'off')
        self.assertFalse(health['coordination_observation']['trained'])
        self.assertFalse(health['coordination_observation']['on_available'])
        self.assertEqual(health['boundaries']['system_version'], 'v0.10.1.1')
        self.assertFalse(health['boundaries']['long_term_memory'])
        self.assertEqual(Path(self.report['runtime_file']), ROOT / 'v0948_next/__init__.py')

    def test_new_and_all_old_aliases_retain_managed_vs_unmanaged_meaning(self):
        for version in ('v01011', 'v01001', 'v0948', 'v0947', 'v0946', 'v0945', 'v0944', 'v0943', 'v0942'):
            self.assertEqual(self.report['aliases'][f'fusion-moa-{version}-general'], {'managed': True})
            self.assertEqual(self.report['aliases'][f'fusion-moa-{version}-solo-d12'], {'managed': False})

    def test_current_model_bindings_and_budgets_preserved(self):
        expected = {'D12': ('qwen38-flash-next-iq3s', 19280), 'D16': ('qwopus38-v2-q8', 19282),
                    'D9': ('qwopus36-v2-q6k', 19283), 'D13': ('muse-glimmer-30b-q4kxl', 19284)}
        for actor, (model, port) in expected.items():
            self.assertEqual(self.report['endpoints'][actor],
                             {'model': model, 'base_url': f'http://127.0.0.1:{port}/v1'})
        boundaries = self.report['health']['boundaries']
        self.assertEqual(boundaries['panel_strategy'], 'proposal_review')
        self.assertEqual(boundaries['default_collaboration_mode'], 'initial_panel')
        self.assertEqual(boundaries['collaboration_event_budget_seconds'], 120)
        self.assertEqual(boundaries['output_contract_recovery_max_tokens'], 512)
        self.assertEqual(boundaries['proposal_review_profiles']['proposal']['max_tokens'], 768)

    def test_caller_environment_wins_and_all_legacy_prefix_fallbacks_remain(self):
        self.assertEqual(self.report['health']['port'], 19999)
        self.assertEqual(list(self.report['version_env'].values()),
                         ['new', 'parent', 'seven', 'six', 'five', 'four', 'fallback'])
        self.assertIn('/runs/fusion-moa-v01001/', self.report['run_dir'])


if __name__ == '__main__':
    unittest.main()
