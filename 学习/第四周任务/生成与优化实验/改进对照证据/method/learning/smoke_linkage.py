"""Check the complete host path with a historical source, without a model call."""
import json
from learning.pilot import Pilot,LEARNING,read,calibrate

study=LEARNING.name=='harness-improvement'
p=Pilot('softmax_v1','20261212_200230_603609_8b4edf' if study else '20261212_165304_748901_a63863',
        work_dir=LEARNING/'smoke'/('managed-context' if study else 'softmax_v1-stage-locks'),arm='C' if study else 'legacy')
p.skill_read=True
source=p.store.load(p.parent,task_key=p.task,task_hash=p.task_hash).files
out=p.preflight({'parent_id':p.parent,'hypothesis':'Host integration self-check using an unchanged device algorithm',
 'evidence':'The historical delivered module already passed its full numerical contract',
 'expected':'Every complete gate passes; this check is excluded from new generation statistics',
 'falsification':'Any host failure or numerical discrepancy invalidates this integration check',
 'source':source[next(iter(source))].decode()+'\n# Host integration smoke: algorithm unchanged.\n'})
assert out['passed'] and out['cases']==19
a=p.measure(p.parent,p.parent,'smoke-aa')
calibrate(a)
b=p.measure(p.parent,p.parent,'smoke-pytorch','pytorch')
profile=p.profile(p.parent,'D07')
if study:
    c=p.measure(p.parent,p.parent,'smoke-aa-pytorch','pytorch-self')
    p.calibration={'generated':calibrate(a),'pytorch':calibrate(c)};p.base=b
    for sid in ('D03','D04'):p.profile(p.parent,sid)
    context=p.initial_context()
    assert context['timing_contract']['candidate_python_wrapper_timed'] is False
    assert set(context['profiles'])=={'D07','D03','D04'}
    assert 'not speed' not in context['platform']['content']
    assert out['equivalent_to']==p.parent
    holdout=p.final_holdout(p.parent)
    assert holdout['passed'],holdout
assert profile['result']['status']=='analyzed' and profile['result']['kernel_timing']
assert p.ledger.wall_costs_sec['evaluate_wall_sec']>0
assert p.ledger.wall_costs_sec['compare_wall_sec']>0
assert p.ledger.wall_costs_sec['profile_wall_sec']>0
p.ledger.save(p.work/'model-ledger.json')
print(json.dumps({'status':'passed','development_cases':19,'timing_shapes':list(a['rows']),
 'profile_evidence':profile['evidence_id'],'model_requests':p.ledger.counts['model_requests_total'],
 'costs':p.ledger.wall_costs_sec}))
