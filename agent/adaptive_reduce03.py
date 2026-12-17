"""Adaptive-03 ReduceSum L01 only, reusing the verified G0 reference."""
import argparse,json,os,time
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


def ask(work,packet,cfg,number):
 options=packet.pop('_options');contract=decisions.schema('reduce_sum_v1',options)
 model=dict(read(CONFIG)['model'],**{k:cfg[k] for k in ('max_tokens','thinking_token_budget','temperature')},compact_vllm_json=True)
 advisor=Advisor(model,system=decisions.SYSTEM,response_schema=contract);request=advisor.request_data(packet)
 if request.get('structured_outputs',{}).get('json')!=contract:raise ValueError('decision schema drift')
 if (work/'request.json').exists():
  state=read(work/'request-state.json')
  if state['status'] not in ('parsed','invalid_response'):raise RuntimeError('unknown request')
  if read(work/'request.json')!=request:raise ValueError('request changed')
  for k in ('request','response'):
   if receipt(work/(k+'.json'))['sha256']!=state[k+'_sha256']:raise ValueError('request evidence changed')
  value=advisor.parse_response((work/'response.json').read_bytes(),(work/'request.json').stat().st_size)[0]
 else:
  with service(CONFIG,str(work)):value=advisor.propose(packet,work,600)[0]
 return decisions.wire_consume('reduce_sum_v1',value,options)


def run(root):
 plan=read(root/'plan.json');cfg=read(bound(plan['config']));os.environ['HLK_ADAPTIVE_TARGETS']=plan['target_registry_json']
 spec=next(x for x in plan['cases'] if x['task']=='reduce_sum_v1' and x['shape']=='L01');g0=read(root/'reduce-g0-final.json');device=verify_assigned_device()
 if g0['device']!=device or device['pci_bus_id']!='0000:86:00.0':raise ValueError('G0/device binding changed')
 report=g0['report'];t,entry=frozen(bound(plan['release']),'reduce_sum_v1');t.target='L01';t.out=root/'reduce_sum_v1';t.pci=device['pci_bus_id'];t.g0=spec['g0'];t.parent=t.store.load(t.g0);t.base=report;t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape'];t.state['spec']['baseline']=g0['evaluation'];t.state['candidates']={t.g0:dict(evaluation=g0['evaluation'])}
 raw=source(t,t.g0);pkg,original=engine.package(t,t.g0,report);g0graph=read(pkg)['cases']['512x4096']['graph'];facts,_=engine.hardware(t,t.g0,pkg,root/'reduce_sum_v1'/'adaptive-hardware',Ledger(root/'cost.jsonl'));history=[];parent=t.g0;source_seen=set();graph_seen={dedup.graph_key(g0graph)};ledger=Ledger(root/'cost.jsonl');ledger.context=dict(task=t.task,shape='L01')
 arithmetic_intensity=(512*4096)/(512*4096*2+512*4)
 with scope.ScopedContainers(t.task,t.target),ledger.instrument():
  for number in (1,2):
   work=root/'reduce_sum_v1'/str(number);work.mkdir(parents=True,exist_ok=True)
   options=decisions.options(t.task,'L01',spec['dims'],facts,[decisions.decision_key(x['decision']) for x in history if x.get('decision')])
   packet=dict(task=t.task,target='L01',dims=spec['dims'],parent_id=parent,g0_id=t.g0,_options=options,
      legal_choices={k:[v['strategy'],*v['parameters'].values()] for k,v in options.items()},choice_columns=['strategy','rows','tile','threads'],hardware=facts,
      g0_source=raw,g0_target_timing=dict(median_us=report['timing']['shapes'][0]['candidate']['wall_group_mean_us']['median_us'],timing_scope=report['timing_scope']),g0_controls=g0['controls'],arithmetic_intensity_elements_per_byte=arithmetic_intensity,
      bw1000_snapshot=dict(device=device,architecture='gfx936',cu=80,wavefront=64,lds_limit_bytes=65536,
                           effective_bandwidth_gbps='unknown:not measured in this run',register_limit='unknown',
                           dynamic_occupancy='unknown',static_instruction_counts='unknown'),
      g0_profile=dict(source_candidate_id=t.g0,source_hash=report['source_hash'],task_hash=report['task_hash'],
                      target_median_us=report['timing']['shapes'][0]['candidate']['wall_group_mean_us']['median_us'],
                      timing_scope=report['timing_scope'],correctness_scope='unchanged full contract'),
      mechanism_request='Use independent-row grouping, column-strided loads and dim=1 partial-sum reduction; preserve full 512-row coverage and one writer per row. Account for cross-block partial-sum merge, synchronization and atomic costs; do not only change threads.',
      constraints=['Wave64','CU=80','LDS<=65536','register pressure must remain bounded; dynamic register count unknown','effective bandwidth unknown; do not claim saturation','FP16 input','FP32 accumulation/output','all columns including tail','no whole-row serial fallback','no atomics unless the complete merge is proven'],
      feedback=decisions.feedback(history,parent,t.g0),tried_decisions=[decisions.decision_key(x['decision']) for x in history if x.get('decision')],no_freeform_source=True)
   row=dict(round=number,parent=parent,source_origin='new_structured_model_decision',phase='decision')
   try:
    with ledger.span('model_wait_and_request',number=number,parent=parent):decision=ask(work,packet,cfg,number)
    row['decision']=decision
    if decision['strategy']=='stop':row['phase']='stop'
    else:
     mutation=decisions.render(raw,t.task,'L01',spec['dims'],decision,facts,report['source_hash']);row['mutation']={k:v for k,v in mutation.items() if k!='source'};key=dedup.source_key(mutation['source'],{'target_registry_sha256':plan['target_registry_sha256']},t.task,'L01',spec['dims']);row['source_key']=key
     if key in source_seen:row.update(phase='source_duplicate',duplicate_of=key)
     else:
      source_seen.add(key);cid=apply(t,parent,source(t,parent),mutation['source']);row['candidate']=cid;proof,data,gg,newpkg=engine.measure(t,work,'candidate',cid,ledger);row['evaluation']=proof
      if data['status']!='provisional_pass':row['phase']='correctness'
      else:
       new_graph=read(newpkg)['cases']['512x4096']['graph'];gkey=dedup.graph_key(new_graph)
       if gkey in graph_seen:row.update(phase='graph_duplicate',error='same device graph')
       else:
        graph_seen.add(gkey);trial=engine.paired(t,work/'vs-parent','vs-parent',parent,cid,ledger);v=trial['summary']['shapes']['L01'];row.update(phase='timed',pair=trial,metrics=dict(wall_vs_parent=v['speedup']),iqr=max(v[k]['relative_iqr'] for k in ('reference','candidate')))
        if v['speedup']>=1.03 and row['iqr']<=.1:parent=cid;row['selected_as_parent']=True;t.state['candidates'][cid]=dict(evaluation=proof)
   except Exception as error:row['phase']='controller_or_request_error';row['error']=type(error).__name__+': '+str(error)[:400]
   freeze(work/'turn.json',row);history.append(row)
   if row['phase'] in ('stop','source_duplicate','graph_duplicate'):break
 result=dict(status='complete',task=t.task,shape='L01',g0=t.g0,selected=parent,history=history,g0_reference=g0,model_requests=sum(1 for h in history if h.get('source_origin')=='new_structured_model_decision'),production_changed=False)
 freeze(root/'reduce-l01-result.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
 cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())
