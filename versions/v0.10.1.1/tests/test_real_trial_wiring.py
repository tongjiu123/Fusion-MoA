"""Small checks for real transport selection and container-scoped task egress."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from randomized_trial.protocol import register, summarize
from randomized_trial.run_cpu import task_network


class DockerFixture:
    def __init__(self, fail_connect=False):
        self.networks={'none'}
        self.calls=[]
        self.fail_connect=fail_connect

    def inspect(self, container):
        if container!='owned': raise ValueError('not owned')
        return {'HostConfig':{'NetworkMode':'none'},
                'NetworkSettings':{'Networks':{name:{} for name in self.networks}}}

    def _isolated(self, value):
        if value['HostConfig']['NetworkMode']!='none': raise ValueError('not isolated')

    def _call(self, kind, operation, name, container):
        self.inspect(container)
        self.calls.append((kind,operation,name,container))
        if name=='bridge' and operation=='connect' and self.fail_connect:
            raise RuntimeError('bridge unavailable')
        if operation=='connect': self.networks.add(name)
        else: self.networks.remove(name)
        return SimpleNamespace(returncode=0)


class RealTrialWiringTests(unittest.TestCase):
    def test_real_registration_needs_explicit_launch_and_remains_not_training_qualified(self):
        spec=json.loads((Path(__file__).resolve().parents[1]/'config/m2b1-route-a.preregistered.template.json').read_text())
        with self.assertRaises(ValueError): register(spec,domain='real_model_intervention')
        registration=register(spec,domain='real_model_intervention',execute_pilot=True)
        self.assertTrue(registration['real_llm'])
        self.assertFalse(registration['training_eligible'])
        report=summarize(registration,[])
        self.assertTrue(report['real_llm'])
        self.assertEqual(len(report['attempts']),4)
        self.assertTrue(all(a['reward'] is None for a in report['attempts']))

    def test_egress_scoped_to_agent_not_host_or_daemon(self):
        docker=DockerFixture()
        with task_network(docker,'owned',internet=True) as network:
            self.assertEqual(set(network['NetworkSettings']['Networks']),{'bridge'})
        self.assertEqual(docker.networks,{'none'})
        self.assertEqual(docker.calls,[('network','disconnect','none','owned'),
            ('network','connect','bridge','owned'),('network','disconnect','bridge','owned'),
            ('network','connect','none','owned')])

    def test_network_restored_on_agent_or_connect_failure(self):
        for fail in (False,True):
            docker=DockerFixture(fail_connect=fail)
            with self.assertRaises(RuntimeError):
                with task_network(docker,'owned',internet=True):
                    raise RuntimeError('agent failed')
            self.assertEqual(docker.networks,{'none'})

    def test_old_cpu_network_unchanged(self):
        docker=DockerFixture()
        with task_network(docker,'owned',internet=False):
            self.assertEqual(docker.networks,{'none'})
        self.assertEqual(docker.calls,[])


if __name__=='__main__': unittest.main()
