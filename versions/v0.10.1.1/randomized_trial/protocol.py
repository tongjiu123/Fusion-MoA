"""Route A registration: distinct initial environments, not common snapshots."""
from copy import deepcopy
from datetime import datetime, timezone
import random
from uuid import uuid4

from collective_context.views import VIEW_MODES

ARMS = ('NO_COLLABORATION','D16_ONLY','D9_ONLY','D16_D9')
CONSULT_SCHEDULE_VERSION = 'consult_points.v1'
DEFAULT_ESTIMAND = 'whole-trial joint candidate contribution; not fixed-state synergy'


def consult_schedule(protocol):
    """Preregistered external tool-bearing request ordinals and optional per-point views.

    Absent (or null) ``consult_points`` is the legacy single target ``[2]``. Views
    are exact ``collective_context.VIEW_MODES`` names or null (inherit the source
    profile); absent or null ``consult_point_views`` means null at every point.
    """
    target=protocol['target_external_request']
    points=protocol.get('consult_points')
    if points is None:
        points=[2]
    if (not isinstance(points,list) or not points or any(type(p) is not int for p in points)
            or points!=sorted(set(points)) or points[0]!=target):
        raise ValueError('consult_points must be sorted unique ints starting at target_external_request')
    views=protocol.get('consult_point_views')
    if views is None:
        views=[None]*len(points)
    if (not isinstance(views,list) or len(views)!=len(points)
            or any(v is not None and (not isinstance(v,str) or v not in VIEW_MODES) for v in views)):
        raise ValueError('consult_point_views must give null or a known view mode for every point')
    return points,views


def register(protocol, *, domain='real_cli_cpu_stub_qualification', execute_pilot=False):
    real = domain == 'real_model_intervention'
    if domain not in ('real_cli_cpu_stub_qualification','real_model_intervention') or (real and not execute_pilot):
        raise ValueError('real-model trials require explicit Pilot launch authorization')
    arms = protocol['arms']
    if (not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms)
            or protocol['attempts'] != len(arms) or protocol['target_external_request'] != 2):
        raise ValueError('unexpected preregistered design')
    if protocol['agent_seconds'] <= 0 or protocol['automatic_retries'] != 0:
        raise ValueError('invalid trial budget/retry protocol')
    points,views=consult_schedule(protocol)
    estimand=protocol.get('estimand',DEFAULT_ESTIMAND)
    order=list(arms)
    random.Random(protocol['seed']).shuffle(order)
    run_id=str(uuid4())
    allocation_id=str(uuid4())
    attempts=[]
    for i,action in enumerate(order):
        attempts.append({'action':action,'run_id':run_id,'allocation_batch_id':allocation_id,
            'trial_id':str(uuid4()),'attempt_id':str(uuid4()),'task_id':str(uuid4()),
            'order_index':i,'seed':protocol['seed'],'assignment_id':str(uuid4()),
            'randomization':'fixed_action_under_external_whole_trial_condition',
            'marginal_assignment_probability':1/len(order),'conditional_assignment_probability':1/(len(order)-i),
            'arm_inclusion_probability':1.0,'independent_environment':True,
            'assignment_hidden_from_prefix':False,'memo_condition':'independent_per_trial_same_policy',
            'condition':protocol.get('condition'),'estimand':estimand,
            'intervention_scope':protocol.get('intervention_scope','whole_trial_D16_D9_candidate_channels_only'),
            'target_external_request':2,'prefix_policy':'initial_panel','followup_policy':'auto',
            'consult_schedule_version':CONSULT_SCHEDULE_VERSION,
            'consult_points':[{'point_index':k,'task_request_index':r,'action':action,'context_view':v}
                              for k,(r,v) in enumerate(zip(points,views))]})
    return {'schema_version':'fusion.randomized_whole_trial.v1',
        'registered_at':datetime.now(timezone.utc).isoformat(),'protocol':deepcopy(protocol),
        'domain':domain,'real_llm':real,'training_eligible':False,
        'explicit_pilot_launch':bool(execute_pilot),
        'run_id':run_id,'allocation_batch_id':allocation_id,'attempts':attempts,
        'same_snapshot_pairing':False,'shared_memo':False,
        'condition':protocol.get('condition'),'estimand':estimand,
        'consult_schedule_version':CONSULT_SCHEDULE_VERSION,'consult_points':list(points),
        'consult_point_views':list(views),
        'allocation_batch_is_not_snapshot_block':True}


def summarize(registration, attempts):
    by_id={row['assignment']['attempt_id']:row for row in attempts}
    if len(by_id)!=len(attempts):
        raise ValueError('one final outcome per attempt')
    rows=[]
    for assigned in registration['attempts']:
        row=by_id.pop(assigned['attempt_id'],None)
        if row is None:
            rows.append({'assignment':assigned,'agent_status':'not_run','reward':None})
        else:
            if row['assignment']!=assigned:
                raise ValueError('assignment changed after registration')
            rows.append(row)
    if by_id:
        raise ValueError('unregistered attempt')
    return {'schema_version':'fusion.randomized_whole_trial.result.v1',
        'domain':registration['domain'],'real_llm':registration['real_llm'],'training_eligible':False,
        'same_snapshot_pairing':False,'shared_memo':False,
        'run_id':registration['run_id'],'attempts':rows,
        'note':('Real-model Pilot; protocol validity, loaded identity, dispatch and external outcomes must be examined; '
                'one task does not establish stable expert effects' if registration['real_llm'] else
                'CPU/stub qualification; no causal effect or model success-rate estimate')}


def _phase_summary(items):
    calls=[c for report in items for c in report.get('model_calls',[])]
    def reported(key):
        known=[(c.get('usage') or {}).get(key) for c in calls]
        return (sum(v for v in known if v is not None) if any(v is not None for v in known) else None,
                sum(v is None for v in known))
    completion,missing_completion=reported('completion_tokens')
    prompt,missing_prompt=reported('prompt_tokens')
    return {'request_count':len(items),'model_calls':len(calls),
        'memo_calls':sum(c.get('purpose')=='memo' for c in calls),
        'expert_calls':sum(c.get('actor') in ('D16','D9','D13') for c in calls),
        'reported_completion_tokens':completion,
        'calls_missing_completion_usage':missing_completion,
        'reported_prompt_tokens':prompt,'calls_missing_prompt_usage':missing_prompt,
        'request_wall_seconds':sum(r['request_wall_seconds'] for r in items)
            if all(r.get('request_wall_seconds') is not None for r in items) else None}


def phase_costs(receipt, events):
    """Associate recorded costs, never invent missing usage or successful effects.

    Only requests that *returned* are associated: every request (also one cancelled
    at the whole-trial deadline, or failed) emits a ``decision_state``, so a
    decision joins the receipt only when its own ``request_end`` status is
    ``returned``. A decision without any ``request_end`` is never assumed returned.
    ``target`` (forced consult points) is also split by ``consult_point_index``;
    a legacy receipt without consult points has its single target as point 0.
    """
    ended={e.get('request_id'):(e.get('data') or {}).get('status')
           for e in events if e.get('event_type')=='request_end'}
    decisions=[e for e in events if e.get('event_type')=='decision_state'
               and ended.get(e.get('request_id'))=='returned']
    requests=[r for r in receipt.get('requests',[]) if r.get('status')=='returned']
    reports={e['request_id']:e['data'] for e in events if e.get('event_type')=='resource_cost'}
    if len(decisions)!=len(requests):
        return {'status':'unassociated_incomplete_requests','phases':None}
    # A point's own observer join key must agree with the serial association.
    joined={r.get('arrival_index'):d.get('request_id') for r,d in zip(requests,decisions)}
    for point in receipt.get('consult_points') or []:
        arrival,observed=point.get('arrival_index'),point.get('observer_request_id')
        if observed is not None and arrival in joined and joined[arrival]!=observed:
            return {'status':'misaligned_consult_point_requests','phases':None}
    legacy_point=0 if 'consult_points' not in receipt else None
    groups={name:[] for name in ('prefix','target','followup','other')}
    by_point={}
    for request,decision in zip(requests,decisions):
        mode=request.get('execution_mode')
        phase=('other' if not request.get('task_request') else
               'target' if mode=='always' else 'prefix' if mode=='initial_panel' else 'followup')
        report=reports.get(decision['request_id'])
        if report is None:
            return {'status':'missing_resource_report','phases':None}
        groups[phase].append(report)
        if phase=='target':
            index=request.get('consult_point_index')
            by_point.setdefault(index if type(index) is int else legacy_point,[]).append(report)
    result={phase:_phase_summary(items) for phase,items in groups.items()}
    result['target']['by_consult_point']=[{'consult_point_index':index,**_phase_summary(by_point[index])}
        for index in sorted(by_point,key=lambda k:(k is None,k if k is not None else 0))]
    return {'status':'associated_by_completed_serial_requests','phases':result,
            'generation_or_gpu_cost_estimated':False}
