import json
from pathlib import Path
import unittest

from randomized_trial.protocol import ARMS, register, summarize, phase_costs
from randomized_trial.run_cpu import agent_terminal
import tempfile


class RandomizedProtocolTests(unittest.TestCase):
    def config(self):
        return json.loads((Path(__file__).resolve().parents[1]/'config/m2b1-route-a.preregistered.template.json').read_text())

    def test_four_fresh_trials_not_a_snapshot_block(self):
        a,b=register(self.config()),register(self.config())
        self.assertEqual([r['action'] for r in a['attempts']],[r['action'] for r in b['attempts']])
        self.assertEqual(set(r['action'] for r in a['attempts']),set(ARMS))
        self.assertNotEqual(a['run_id'],b['run_id'])
        self.assertEqual(len({r['task_id'] for r in a['attempts']}),4)
        self.assertFalse(a['same_snapshot_pairing'])
        self.assertFalse(a['shared_memo'])
        self.assertFalse(a['training_eligible'])
        for row in a['attempts']:
            self.assertNotIn('snapshot_id',row)
            self.assertNotIn('block_id',row)
            self.assertEqual(row['arm_inclusion_probability'],1)

    def test_cpu_qualification_cannot_register_live_gpu_domain(self):
        with self.assertRaises(ValueError): register(self.config(),domain='real_model')

    def test_missing_attempt_is_retained_without_imputed_reward(self):
        registration=register(self.config())
        summary=summarize(registration,[{'assignment':registration['attempts'][0],
            'reward':0,'agent_status':'completed'}])
        self.assertEqual(len(summary['attempts']),4)
        self.assertEqual(summary['attempts'][0]['reward'],0)
        self.assertIsNone(summary['attempts'][1]['reward'])
        self.assertEqual(summary['attempts'][1]['agent_status'],'not_run')

    def test_duplicate_final_outcome_rejected(self):
        registration=register(self.config())
        outcome={'assignment':registration['attempts'][0],'reward':None}
        with self.assertRaises(ValueError): summarize(registration,[outcome,outcome])

    def test_changed_assignment_not_redefined_by_expert_completion(self):
        registration=register(self.config())
        altered={**registration['attempts'][0],'action':'NO_COLLABORATION'}
        if altered==registration['attempts'][0]: altered['action']='D9_ONLY'
        with self.assertRaises(ValueError): summarize(registration,[{'assignment':altered,'reward':1}])

    def test_actual_claude_terminal_required_not_process_exit_only(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'agent.txt'
            self.assertFalse(agent_terminal(path)['result_present'])
            path.write_text('warning\n'+json.dumps({'type':'result','subtype':'success','is_error':False})+'\n')
            result=agent_terminal(path)
            self.assertTrue(result['result_present'])
            self.assertFalse(result['is_error'])

    def test_costs_are_not_imputed_and_incomplete_requests_not_misaligned(self):
        receipt={'requests':[{'status':'returned','task_request':True,'execution_mode':'always'}]}
        events=[{'event_type':'decision_state','request_id':'a'},
                {'event_type':'resource_cost','request_id':'a','data':{'model_calls':[
                    {'actor':'D12','purpose':'memo','usage':{}}],'request_wall_seconds':2.0}},
                {'event_type':'request_end','request_id':'a','data':{'status':'returned'}}]
        measured=phase_costs(receipt,events)['phases']['target']
        self.assertEqual(measured['memo_calls'],1)
        self.assertIsNone(measured['reported_completion_tokens'])
        self.assertEqual(measured['request_wall_seconds'],2.0)
        # A legacy receipt (no consult_points) has its one target as point 0.
        self.assertEqual([(p['consult_point_index'],p['request_count'],p['memo_calls'])
                          for p in measured['by_consult_point']],[(0,1,1)])
        self.assertIsNone(phase_costs({'requests':[]},events)['phases'])
        # A decision without its request_end is never assumed to have returned.
        self.assertEqual(phase_costs(receipt,events[:2])['status'],'unassociated_incomplete_requests')

    @staticmethod
    def _request_events(request_id,status,calls,wall=1.0):
        return [{'event_type':'decision_state','request_id':request_id},
                {'event_type':'resource_cost','request_id':request_id,
                 'data':{'model_calls':calls,'request_wall_seconds':wall}},
                {'event_type':'request_end','request_id':request_id,'data':{'status':status}}]

    def test_cancelled_request_does_not_unassociate_costs_and_points_are_split(self):
        """Review F2: a deadline-cancelled request still emits decision_state."""
        def call(actor,purpose,completion=None,prompt=None):
            return {'actor':actor,'purpose':purpose,
                    'usage':{'completion_tokens':completion,'prompt_tokens':prompt,'total_tokens':None}}
        consult=[call('D12','memo',10,100),call('D16','review',5,50),call('D9','review',None,40)]
        executor=[call('D12','executor',3,30)]
        modes=['initial_panel','always','auto','always','auto','always']
        points=[None,0,None,1,None,2]
        receipt={'requests':[{'arrival_index':i+1,'status':'returned','task_request':True,'execution_mode':m,
                              'consult_point_index':k} for i,(m,k) in enumerate(zip(modes,points))],
                 'consult_points':[{'point_index':0,'arrival_index':2,'observer_request_id':'r2'},
                                   {'point_index':1,'arrival_index':4,'observer_request_id':'r4'},
                                   {'point_index':2,'arrival_index':6,'observer_request_id':'r6'}]}
        receipt['requests'][-1]['status']='cancelled'
        events=[]
        for i,(mode,point) in enumerate(zip(modes,points)):
            calls=(consult+executor) if mode in ('always','initial_panel') else executor
            events+=self._request_events(f'r{i+1}','cancelled' if i==5 else 'returned',calls)
        # Before the fix the cancelled 6th decision broke the count association.
        costs=phase_costs(receipt,events)
        self.assertEqual(costs['status'],'associated_by_completed_serial_requests')
        phases=costs['phases']
        self.assertEqual({k:v['request_count'] for k,v in phases.items()},
                         {'prefix':1,'target':2,'followup':2,'other':0})
        target=phases['target']
        self.assertEqual((target['memo_calls'],target['expert_calls'],target['reported_completion_tokens'],
                          target["calls_missing_completion_usage"],target["reported_prompt_tokens"]),(2,4,36,2,440))
        split=target['by_consult_point']
        self.assertEqual([(p['consult_point_index'],p['request_count'],p['memo_calls'],p['expert_calls'],
                           p['reported_completion_tokens']) for p in split],[(0,1,1,2,18),(1,1,1,2,18)])
        # The legacy keys are unchanged.
        for phase in phases.values():
            self.assertTrue({'request_count','model_calls','memo_calls','expert_calls','reported_completion_tokens',
                             'calls_missing_completion_usage','request_wall_seconds'} <= set(phase))
        # An error-ended request is excluded in the same way.
        errored=[{**e,'data':{'status':'error'}} if e['event_type']=='request_end' and e['request_id']=='r6' else e
                 for e in events]
        receipt['requests'][-1]['status']='error'
        self.assertEqual(phase_costs(receipt,errored)['status'],'associated_by_completed_serial_requests')
        # A point whose observer join key disagrees with the serial order is refused.
        receipt['consult_points'][1]['observer_request_id']='r3'
        self.assertEqual(phase_costs(receipt,events),{'status':'misaligned_consult_point_requests','phases':None})


if __name__=='__main__': unittest.main()
