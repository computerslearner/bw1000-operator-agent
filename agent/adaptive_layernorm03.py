"""Adaptive-03 LayerNorm L02 only: reuse successful G0 reference, then <=2 decisions."""
import argparse
import json
import os
import time
from pathlib import Path

from agent.advisor import Advisor
from agent.generation import read
from agent.matrix_sweep import freeze,source,frozen
from agent.source_scoring import bound,receipt
from agent.study_search import apply
from agent.v2_suite import CONFIG,service
from runner.device import verify_assigned_device

if __package__:
    from . import adaptive_scope as scope,adaptive_decisions as decisions,adaptive_development as engine,adaptive_policy as dedup
    from .cooperative_cost import Ledger
else:
    import adaptive_scope as scope,adaptive_decisions as decisions,adaptive_development as engine,adaptive_policy as dedup
    from cooperative_cost import Ledger


def ask(work,packet,cfg):
    options=packet.pop('_options');wire=packet;contract=decisions.schema('layernorm_compat_v1',options)
    model=dict(read(CONFIG)['model'],**{k:cfg[k] for k in ('max_tokens','thinking_token_budget','temperature')},compact_vllm_json=True)
    advisor=Advisor(model,system=decisions.SYSTEM,response_schema=contract);request=advisor.request_data(wire)
    if request.get('structured_outputs',{}).get('json')!=contract:raise ValueError('decision schema drift')
    if (work/'request.json').exists():
        state=read(work/'request-state.json')
        if state['status'] not in ('parsed','invalid_response'):raise RuntimeError('unknown request not resent')
        if read(work/'request.json')!=request:raise ValueError('request changed')
        for k in ('request','response'):
            if receipt(work/(k+'.json'))['sha256']!=state[k+'_sha256']:raise ValueError('request evidence changed')
        value=advisor.parse_response((work/'response.json').read_bytes(),(work/'request.json').stat().st_size)[0]
    else:
        with service(CONFIG,str(work)):value=advisor.propose(wire,work,600)[0]
    return decisions.wire_consume('layernorm_compat_v1',value,options)


def run(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']));os.environ['HLK_ADAPTIVE_TARGETS']=plan['target_registry_json']
    spec=next(x for x in plan['cases'] if x['task']=='layernorm_compat_v1' and x['shape']=='L02')
    g0=read(root/'g0-final.json');device=verify_assigned_device()
    if device['pci_bus_id']!='0000:86:00.0' or g0['device']!=device:raise ValueError('G0/device binding changed')
    report=g0['report'];t,entry=frozen(bound(plan['release']),'layernorm_compat_v1');t.target='L02';t.out=root/'layernorm_compat_v1';t.pci=device['pci_bus_id'];t.g0=spec['g0'];t.parent=t.store.load(t.g0);t.base=report
    t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape'];t.state['spec']['baseline']=g0['evaluation'];t.state['candidates']={t.g0:dict(evaluation=g0['evaluation'])}
    raw=source(t,t.g0);pkg,original=engine.package(t,t.g0,report);g0graph=read(pkg)['cases']['2048x4096']['graph'];facts,_=engine.hardware(t,t.g0,pkg,root/'layernorm_compat_v1'/'adaptive-hardware',Ledger(root/'cost.jsonl'))
    history=[];parent=t.g0;graphs={t.g0:original};packages={t.g0:pkg};source_seen={dedup.source_key(raw,dict(target_registry_sha256=plan['target_registry_sha256']),t.task,'L02',spec['dims']):t.g0};graph_seen={dedup.graph_key(g0graph):t.g0}
    ledger=Ledger(root/'cost.jsonl');ledger.context=dict(task=t.task,shape='L02')
    with scope.ScopedContainers(t.task,t.target),ledger.instrument():
        for number in (1,2):
            work=root/'layernorm_compat_v1'/str(number);work.mkdir(parents=True,exist_ok=True)
            options=decisions.options(t.task,'L02',spec['dims'],facts,[decisions.decision_key(x['decision']) for x in history if x.get('decision')])
            packet=dict(task=t.task,target='L02',dims=spec['dims'],parent_id=parent,g0_id=t.g0,_options=options,
                legal_choices={k:[v['strategy'],*v['parameters'].values()] for k,v in options.items()},choice_columns=['strategy','tile','threads'],hardware=facts,
                g0_source=raw,g0_target_timing=dict(median_us=report['timing']['shapes'][0]['candidate']['wall_group_mean_us']['median_us'],timing_scope=report['timing_scope']),
                g0_controls=g0['controls'],source_facts=dict(source_sha256=report['source_hash'],abi={'X':'X','Gamma':'Gamma','Beta':'Beta','Y':'Y'},
                    math='FP16 X/Gamma/Beta/Y; FP32 mean and centered variance; epsilon=1e-5; one FP16 output rounding'),
                constraints=['row_cache tile=N=4096','complete row coverage','Wave64','LDS <=65536','FP32 centered variance','no final-tile-as-row'],
                feedback=decisions.feedback(history,parent,t.g0),tried_decisions=[decisions.decision_key(x['decision']) for x in history if x.get('decision')],no_freeform_source=True)
            row=dict(round=number,parent=parent,source_origin='new_structured_model_decision',phase='decision')
            try:
                with ledger.span('model_wait_and_request',number=number,parent=parent):decision=ask(work,packet,cfg)
                row['decision']=decision;mutation=decisions.render(raw,t.task,'L02',spec['dims'],decision,facts,report['source_hash'])
                if mutation is None:row['phase']='stop'
                else:
                    row['mutation']={k:v for k,v in mutation.items() if k!='source'};key=dedup.source_key(mutation['source'],dict(target_registry_sha256=plan['target_registry_sha256']),t.task,'L02',spec['dims']);row['source_key']=key
                    if key in source_seen:row.update(phase='source_duplicate',duplicate_of=source_seen[key])
                    else:
                        cid=apply(t,parent,source(t,parent),mutation['source']);source_seen[key]=cid;row['candidate']=cid
                        proof,data,gg,newpkg=engine.measure(t,work,'candidate',cid,ledger);row['evaluation']=proof
                        if data['status']!='provisional_pass':row['phase']='correctness'
                        elif gg['L02']==original['L02']:row.update(phase='graph_duplicate',error='same target graph')
                        else:
                            packages[cid]=newpkg;graphs[cid]=gg;new_graph=read(newpkg)['cases']['2048x4096']['graph'];gkey=dedup.graph_key(new_graph)
                            if gkey in graph_seen:row.update(phase='graph_duplicate',duplicate_of=graph_seen[gkey])
                            else:
                                graph_seen[gkey]=cid;trial=engine.paired(t,work/'vs-parent', 'vs-parent',parent,cid,ledger);v=trial['summary']['shapes']['L02'];row.update(phase='timed',pair=trial,metrics=dict(wall_vs_parent=v['speedup']),iqr=max(v[k]['relative_iqr'] for k in ('reference','candidate')))
                                if v['speedup']>=1.03 and row['iqr']<=.1:parent=cid;row['selected_as_parent']=True;t.state['candidates'][cid]=dict(evaluation=proof)
            except Exception as error:row['phase']='controller_or_request_error';row['error']=type(error).__name__+': '+str(error)[:400]
            freeze(work/'turn.json',row);history.append(row)
            if row['phase'] in ('stop','source_duplicate','graph_duplicate'):break
    result=dict(status='complete',task=t.task,shape='L02',g0=t.g0,selected=parent if parent!=t.g0 else t.g0,history=history,
                g0_reference=g0,model_requests=sum(1 for x in history if x.get('source_origin')=='new_structured_model_decision'),production_changed=False)
    freeze(root/'layernorm-l02-result.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())
