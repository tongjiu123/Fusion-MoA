"""Actual pinned LiteLLM pre-call hook: optional opaque research scope only."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
import copy, json, os, socket, sys
from uuid import UUID
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['FUSION_TERMINAL_COMPAT'] = '1'
def deny(*a, **k): raise AssertionError('offline only')
socket.create_connection = socket.socket.connect = deny
sys.path.insert(0, sys.argv[1])
import callback
scope = {k:str(UUID(int=n)) for n,k in enumerate(('run_id','trial_id','attempt_id'),1)}
def invoke(metadata, headers=None, stale=False):
    source = {'messages':[{'role':'user','content':'private-canary'}], 'metadata': {'kept':'value'}}
    if stale: source['metadata']['collective_scope'] = scope
    outgoing = copy.deepcopy(source)
    request = {'body':{'metadata':metadata}, 'headers':headers or {}}
    original = copy.deepcopy(request)
    callback.proxy_handler_instance.log_pre_api_call(None, None, {
      'litellm_params':{'custom_llm_provider':'openai','proxy_server_request':request},
      'additional_args':{'complete_input_dict':outgoing}})
    assert request == original
    assert outgoing['messages'] == source['messages']
    return outgoing['metadata']
headers = {'X-Fusion-Task-ID':'task-opaque', **{'X-Fusion-'+k.replace('_','-'):v for k,v in scope.items()}}
print(json.dumps({'scope':scope,
 'metadata':invoke({'task_id':'task-opaque','collective_scope':scope}),
 'headers':invoke({}, headers),
 'invalid':invoke({'task_id':'task-opaque','collective_scope':{'run_id':'bad'}}, headers),
 'old':invoke({'task_id':'task-opaque'}),
 'missing_task':invoke({'collective_scope':scope}),
 'stale':invoke({'task_id':'task-opaque','collective_scope':{'run_id':'bad'}}, headers, stale=True),
 'stale_without_task':invoke({}, stale=True)}))
'''


class CollectiveBridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        python = os.environ.get("FUSION_M1_BRIDGE_PYTHON", sys.executable)
        result = subprocess.run([python, "-B", "-c", PROBE, str(ROOT / "adapters/claude_bridge")],
                                capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise AssertionError(result.stderr)
        cls.report = json.loads(result.stdout.strip().splitlines()[-1])

    def test_explicit_metadata_and_headers_preserve_same_scope(self):
        self.assertEqual(self.report["metadata"], self.report["headers"])
        self.assertEqual(self.report["metadata"]["collective_scope"], self.report["scope"])
        self.assertEqual(self.report["metadata"]["task_id"], "task-opaque")

    def test_invalid_explicit_scope_does_not_fall_back_to_headers(self):
        self.assertNotIn("collective_scope", self.report["invalid"])
        self.assertNotIn("collective_scope", self.report["stale"])
        self.assertNotIn("collective_scope", self.report["stale_without_task"])

    def test_old_requests_and_missing_task_are_not_assigned_synthetic_scopes(self):
        self.assertEqual(self.report["old"], {"kept":"value", "task_id":"task-opaque"})
        self.assertEqual(self.report["missing_task"], {"kept":"value"})


if __name__ == "__main__":
    unittest.main()
