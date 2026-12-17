"""Adaptive-03 offline gate: replay adaptive-02 responses and validate new-shape menus."""
import argparse
import ast
import json
import os
import hashlib
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import freeze as record
from agent.source_scoring import bound,receipt
if __package__:
    from . import adaptive_decisions as d
    from . import adaptive_offline_edits as host
else:
    import adaptive_decisions as d
    import adaptive_offline_edits as host


def run(root):
    plan=read(root/'plan.json');history_origin=bound(plan['history_origin']).parent;g0_origin=bound(plan['g0_origin']).parent
    registry=plan['target_registry_json']
    if hashlib.sha256(registry.encode()).hexdigest()!=plan['target_registry_sha256']:raise ValueError('target registry hash changed')
    os.environ['HLK_ADAPTIVE_TARGETS']=registry
    rows=[];transforms=0;history=[]
    for spec in plan['cases']:
        task,shape,dims=spec['task'],spec['shape'],spec['dims'];base=next(v for v in read(history_origin/'plan.json')['cases'] if v['task']==task)
        delivery=read(g0_origin/task/'A'/'delivery.json');score=read(bound(delivery['baseline']));raw=Path(score['source_path']).read_text()
        if score['source_hash']!=__import__('hashlib').sha256(raw.encode()).hexdigest():raise ValueError('G0 source hash drift')
        old_folder=history_origin/task
        for n in (1,2):
            work=old_folder/str(n)
            if not (work/'turn.json').exists():
                history.append(dict(task=task,round=n,old_phase='not_dispatched',new_model_calls=0,source_origin='adaptive02_stop_before_dispatch'))
                continue
            turn=read(work/'turn.json')
            state_file=work/'request-state.json'
            if state_file.exists():
                state=read(state_file)
                for kind in ('request','response'):
                    if receipt(work/(kind+'.json'))['sha256']!=state[kind+'_sha256']:raise ValueError('historical response changed')
                history.append(dict(task=task,round=n,old_phase=turn['phase'],request=receipt(work/'request.json'),response=receipt(work/'response.json'),turn=receipt(work/'turn.json'),new_model_calls=1))
            else:
                if n!=1 or task!='matmul_v1' or turn.get('source_origin')!='historical_model_proposal':raise ValueError('unbound missing historical response')
                history.append(dict(task=task,round=n,old_phase=turn['phase'],turn=receipt(work/'turn.json'),new_model_calls=0,source_origin='historical_model_proposal'))
        first_turn=read(old_folder/'1/turn.json')
        if (old_folder/'1/request.json').exists():
            request=read(old_folder/'1/request.json');packet=json.loads(request['messages'][1]['content']);facts=packet['hardware']
        else:
            facts=first_turn['hardware']
        choices=d.options(task,shape,dims,facts)
        if len(choices)>12 or not choices:raise ValueError('new-shape joint menu invalid')
        for key,value in choices.items():
            decision=d.wire_consume(task,dict(choice=key,hypothesis='offline representative'),choices)
            result=d.render(raw,task,shape,dims,decision,facts,score['source_hash']);ast.parse(result['source']);transforms+=1
            tree=ast.parse(result['source']);fallback=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_adaptive2_fallback');fallback.name='build'
            original=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='build')
            if ast.dump(fallback)!=ast.dump(original):raise ValueError('non-target fallback changed')
        rows.append(dict(task=task,shape=shape,dims=dims,axes=spec['axes'],joint_choices=len(choices),
                         source_hash=score['source_hash'],transforms=transforms))
    record(root/'offline.json',dict(passed=True,history=history,new_shape_rows=rows,syntax_checked_transforms=transforms,
        new_requests=0,compilations=0,device_runs=0,performance_claim=False,
        code=receipt(Path(__file__)),note='adaptive-02 responses are replayed as immutable history; adaptive-03 menus and transforms are offline only'))
    print('adaptive03 offline passed',len(history),'historical responses',transforms,'new-shape transforms')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())
