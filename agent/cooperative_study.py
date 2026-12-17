"""One preregistered end-to-end A/B cohort. No resampling or extra attempts."""
import argparse
import ast
import hashlib
import json
import time
from pathlib import Path

from agent import generation
from agent.advisor import Advisor
from agent.body_search import check
from agent.exploration import graph
from agent.generation import read
from agent.inherited_search import checked_pair
from agent.matrix_sweep import freeze,frozen,source
from agent.reduce_start import freeze_v2
from agent.source_scoring import bound,receipt
from agent.study_search import apply
from agent.v2_suite import CONFIG,REPAIR,admitted,service
from analysis.body_results import compare
from optimization.device_worker import CACHE
from agent.schedule_search import fingerprints
from runner.contract import ROOT,report_run_id
from runner.device import verify_assigned_device

if __package__:
    from . import cooperative_edit as edit
    from .cooperative_cost import Ledger,handoff_key
    from . import raw_smoke
else:
    import cooperative_edit as edit
    from cooperative_cost import Ledger,handoff_key
    import raw_smoke


def graphs(t,cid,report):
    package,=[p for p in CACHE.glob('*/'+cid+'.json') if receipt(p)['sha256']==report['device_packages'][cid]]
    return fingerprints(read(package)['cases'],t.dims),receipt(package)


def prepare(root,config,source_plan):
    root.mkdir(parents=True,exist_ok=True)
    cfg=read(config)
    if hashlib.sha256((ROOT/'configs/thesis_dev_v2_shapes.json').read_bytes()).hexdigest()!=cfg['shape_sha256']:
        raise ValueError('shape registry changed')
    if receipt(ROOT/cfg['F_release'])['sha256']!=cfg['F_sha256']:raise ValueError('frozen F changed')
    configurations=[]
    records=[]
    for case in cfg['cases']:
        row=dict(case,runs={})
        for arm in ('A','B'):
            conf=read(ROOT/'configs/source_generation_contract.json')
            if arm=='B':
                tokens,think=cfg['generation_B'][case['task']]
                conf['model'].update(max_tokens=tokens,thinking_token_budget=think,
                     source_output_tokens=tokens-think,generation_first_draft='compact_module_v1')
            file=root/(case['task']+'-'+arm+'.json');freeze(file,conf)
            configurations.append(receipt(file))
            row['runs'][arm]=dict(run=report_run_id(),config=receipt(file))
        records.append(row)
    # Reuse immutable IDs on resume. Never allocate a new cohort by rerunning prepare.
    plan=root/'plan.json'
    if plan.exists():
        old=read(plan)
        if old['config']!=receipt(config) or old['source_plan']!=receipt(source_plan):raise ValueError('plan drift')
        for ref in old['code']+old['A_code']+old['generation_configs']:bound(ref)
        return old
    code=[receipt(Path(__file__).with_name(n+'.py')) for n in
          ('cooperative_study','cooperative_edit','cooperative_cost','cooperative_offline','raw_last','raw_smoke','raw_edit','raw_search','raw_verify')]
    legacy=[receipt(p) for p in sorted((Path(__file__).parent/'baseline_A').glob('*.py')) if p.name!='__init__.py']
    freeze(plan,dict(config=receipt(config),source_plan=receipt(source_plan),code=code,A_code=legacy,
                    generation_configs=configurations,cases=records,F=receipt(ROOT/cfg['F_release']),
                    model=receipt(CONFIG),formal_performance_eligible=False))
    return read(plan)


def generate(folder,task,run,config,ledger):
    file=generation.RUNS/run/'generation.json'
    if not file.exists():
        with ledger.span('generation_prepare',run=run):generation.prepare(task,run_id=run,config_path=config)
    state=read(file)
    if bound(state['config'])!=config or state['task']!=task:raise ValueError('generation drift')
    while state['status']!='provisional_pass':
        previous_calls=state['model_calls']
        if state['status']=='awaiting_model':
            action=lambda:generation.resume(run,defer_device=True)
            kind='generation_first_request'
        elif state['status']=='awaiting_device':
            action=lambda:generation.resume(run)
            kind='generation_compile_and_independent_validation'
        elif state['status'] in REPAIR and previous_calls<2:
            action=lambda:generation.repair(run,budget=2,defer_device=True)
            kind='generation_single_repair'
        else:break
        with ledger.span(kind,run=run,prior_status=state['status'],calls=previous_calls):
            try:
                if state['status']=='awaiting_device':
                    with admitted(folder,verify_assigned_device()['pci_bus_id']):action()
                else:
                    with service(config,run):action()
            except (ValueError,SyntaxError,RuntimeError) as exc:
                state=read(file)
                if state['status'] not in REPAIR:raise
            state=read(file)
        if state['model_calls']>2:raise ValueError('generation request overflow')
        if state['model_calls']==previous_calls and state['status'] not in ('awaiting_device','provisional_pass'):
            if state['status'] in REPAIR and state['model_calls']<2:continue
            break
    return state


def handoff(t,folder,run,arm,ledger):
    start=folder/'handoff'
    with ledger.span('handoff_cache_lookup',run=run,arm=arm) as span:
        hit=(start/'baseline.json').exists();span['facts']['hit']=hit
    if not hit:
        with ledger.span('handoff_compile_validate_time',run=run):
            with admitted(folder,t.pci):freeze_v2(run,start,t.task,prepared=True)
    proof=read(start/'baseline.json');r=read(bound(proof['timed']))
    t.g0=proof['candidate'];t.parent=t.store.load(t.g0);t.base=r
    t.state['spec']['baseline']=proof['timed'];t.state['candidates']={t.g0:dict(evaluation=proof['timed'])}
    with ledger.span('handoff_manifest',candidate=t.g0):
        g,pkg=graphs(t,t.g0,r);raw=source(t,t.g0)
        if r['source_hash']!=hashlib.sha256(raw.encode()).hexdigest() or r['device']!=verify_assigned_device():
            raise ValueError('handoff source/PCI drift')
        try:abi=edit.raw_last.mapping(raw,t.task)
        except ValueError:abi={'status':'not_uniquely_extractable','fallback':'whole_kernel_rewrite_only'}
        manifest=dict(generation=receipt(generation.RUNS/run/'generation.json'),delivery=proof['delivery'],
                      baseline=proof['timed'],validation=proof['validation'],check=proof['check'],
                      package=pkg,candidate=t.g0,graphs=g,ast=edit.identity(raw),abi=abi,
                      binding=handoff_key(r,r['source_hash'],t.parent.manifest_sha256,pkg),
                      status='correct',new_reuse=arm=='B')
        freeze(folder/'delivery.json',manifest)
    return manifest


def ask_B(work,payload,cap):
    props=dict(action=dict(type='string',enum=['schedule','local','kernel','stop']),
               hypothesis=dict(type='string'),body=dict(type='string'),
               edits=dict(type='array',maxItems=2,items=dict(type='object',properties={k:dict(type='string') for k in ('old','new')},required=['old','new'],additionalProperties=False)))
    advisor=Advisor(dict(read(CONFIG)['model'],max_tokens=cap,thinking_token_budget=min(384,cap//4),compact_vllm_json=True),
                    system=edit.SYSTEM,response_schema=dict(type='object',properties=props,required=list(props),additionalProperties=False))
    if (work/'request.json').exists():
        state=read(work/'request-state.json')
        if state['status'] not in ('parsed','invalid_response') or read(work/'request.json')!=advisor.request_data(payload):
            raise RuntimeError('unknown/changed request')
        for k in ('request','response'):
            if receipt(work/(k+'.json'))['sha256']!=state[k+'_sha256']:raise ValueError('request evidence drift')
        return advisor.parse_response((work/'response.json').read_bytes(),(work/'request.json').stat().st_size)[0]
    with service(CONFIG,str(work)):return advisor.propose(payload,work,600)[0]


def evaluate(t,work,cid,all_graphs,history,parent,ledger):
    # Same evaluator and single G0 pairing as A, with distinct trial stages for every new candidate.
    with ledger.span('candidate_compile_validate_screen',candidate=cid,parent=parent):
        row=raw_smoke.evaluate(t,work,cid,all_graphs,history)
    if row['phase']=='correctness':
        report=read(bound(row['evaluation']))
        row['numeric_examples']=[{k:c[k] for k in ('shape_id','status','max_abs_error','bad_element_count') if k in c}
              for c in report['correctness']['cases'] if c['status']!='provisional_pass'][:2]
    return row


def optimize(t,folder,shape,arm,manifest,ledger,cfg):
    from baseline_A import raw_last as legacy
    t.target=shape;workroot=folder/shape;workroot.mkdir(exist_ok=True)
    finalfile=workroot/('effective-result.json' if arm=='A' else 'result.json')
    if finalfile.exists():return read(finalfile)
    raw=source(t,t.g0);original=manifest['graphs'];all_graphs={t.g0:original}
    parent=t.g0;native_repeat=0.
    try:_,initial_body=edit.core(raw);state=dict(mode='original',body=initial_body)
    except ValueError:initial_body='';state=dict(mode='canonical',body='')
    history=[];seen={edit.identity(edit.canonical_names(raw,t.task,initial_body))};winner=t.g0
    if arm=='A':
        try:legacy.mapping(raw,t.task)
        except ValueError as exc:
            result=dict(g0=t.g0,baseline=t.state['candidates'][t.g0]['evaluation'],selected=t.g0,
                evaluation=t.state['candidates'][t.g0]['evaluation'],graphs=original,history=[],correct_delivery=True,
                new_candidate=False,optimizer_status='unsupported_G0',error=str(exc),native_reference_repeat_seconds=0.)
            freeze(finalfile,result);return result
    if arm=='A':
        # Original raw_last rebuilt its own reference on each target.
        repeat_started=time.monotonic()
        with ledger.span('A_native_reference_repeat',shape=shape):raw_smoke.start(t,verify_assigned_device(),workroot/'reference')
        native_repeat=time.monotonic()-repeat_started
    else:
        with ledger.span('B_shared_handoff_lookup',shape=shape) as event:
            report=read(bound(manifest['baseline']))
            live=handoff_key(report,hashlib.sha256(raw.encode()).hexdigest(),t.store.load(t.g0).manifest_sha256,manifest['package'])
            if live!=manifest['binding']:raise ValueError('shared handoff invalidated')
            bound(manifest['package']);event['facts']['hit']=True
    for number in (1,2):
        outbound=workroot/str(number)
        correction=arm=='A' and (outbound/'turn.json').exists() and 'missing required proposal fields: action' in read(outbound/'turn.json').get('error','')
        turn=outbound/'adapter-correction' if correction else outbound
        turn.mkdir(parents=True,exist_ok=True)
        cap=3072 if number==1 or arm=='A' else (512 if history[-1].get('action')=='schedule' and history[-1]['phase']=='timed' else 1536)
        if arm=='A':payload=legacy.compact(raw,t.task,shape,t.dims[shape],graph(t,t.g0,original[shape]),history)
        else:
            payload=dict(task=t.task,target=shape,dims=t.dims[shape],g0=raw if number==1 else None,
                         parent_id=parent,editable_body=state['body'],editable_mode=state['mode'],
                         canonical_abi=manifest['abi'],semantics=raw_smoke.SEMANTICS[t.task],
                         hardware=dict(target='gfx936',wave=64,cu=80,lds_limit=65536),
                         launch=legacy.launch_summary(graph(t,parent,all_graphs[parent][shape])),
                         previous=[dict(feedback=edit.feedback(history[-1]),failed_body=history[-1].get('body') if history[-1]['phase'] not in ('timed','duplicate') else None,
                                        tried_action=history[-1].get('action'),forbidden_ast=history[-1].get('ast'))] if history else [],
                         history_knowledge=[])
        if (turn/'turn.json').exists():
            row=read(turn/'turn.json')
            # Existing responses are hash-checked by the unchanged request parser before restoring state.
            if arm=='A':legacy.ask(turn,payload,dict(max_tokens=3072,thinking_token_budget=384,temperature=.7))
            else:ask_B(turn,payload,cap)
            if row.get('evaluation') and read(bound(row['evaluation']))['status']=='provisional_pass':
                t.state['candidates'][row['candidate']]=dict(evaluation=row['evaluation'])
            if row['phase']=='timed':all_graphs[row['candidate']]=original|{shape:row['graph']}
        else:
            row=dict(phase='parse',parent=parent,arm=arm,cap=cap)
            with ledger.span('optimization_model_wait_and_request',shape=shape,number=number,parent=parent):
                try:
                    if correction:
                        req=read(outbound/'request.json');rs=read(outbound/'request-state.json')
                        for k in ('request','response'):
                            if receipt(outbound/(k+'.json'))['sha256']!=rs[k+'_sha256']:raise ValueError('changed original response')
                        schema=req['structured_outputs']['json']
                        if set(schema['required'])!={'hypothesis','body'}:raise ValueError('unexpected legacy schema')
                        proposal=json.loads(read(outbound/'response.json')['choices'][0]['message']['content'])
                        row.update(adapter_correction=True,original_response=receipt(outbound/'response.json'),
                                   original_request=receipt(outbound/'request.json'),
                                   feedback_contaminated=number>1)
                    else:
                        proposal=legacy.ask(turn,payload,dict(max_tokens=3072,thinking_token_budget=384,temperature=.7)) if arm=='A' else ask_B(turn,payload,cap)
                    required={'body','hypothesis'} if arm=='A' else {'action','body','hypothesis','edits'}
                    if not isinstance(proposal,dict) or not required.issubset(proposal):
                        raise ValueError('missing required proposal fields: '+','.join(sorted(required-set(proposal or {}))))
                    row.update(proposal)
                    if arm=='A':row['action']='SOURCE'
                except (ValueError,SyntaxError) as exc:row['error']=str(exc)[:280]
            if 'error' not in row:
                try:
                    if arm=='A':
                        if row['action']=='STOP':row['phase']='stop';text=None
                        else:
                            code=legacy.guard(raw,t.task,t.dims[shape],row['body']);row['ast']=legacy.signature(code)
                            if any(h.get('ast')==row['ast'] for h in history):row.update(phase='duplicate',error='repeated normalized AST');text=None
                            else:text=legacy.raw_smoke.render(raw,t.task,t.dims[shape],code)
                    else:
                        mutation=edit.edit(raw,t.task,t.dims[shape],state,proposal)
                        if mutation is None:row['phase']='stop';text=None
                        else:
                            row['mutation']={k:v for k,v in mutation.items() if k!='source'};row['ast']=mutation['ast']
                            if row['ast'] in seen:row.update(phase='duplicate',error='repeated normalized AST');text=None
                            else:text=mutation['source']
                    if text:
                        cid=apply(t,parent,source(t,parent),text)
                        row.update(evaluate(t,turn,cid,all_graphs,history,parent,ledger))
                except (ValueError,SyntaxError) as exc:row['error']=str(exc)[:280]
            freeze(turn/'turn.json',row)
        history.append(row)
        if row.get('ast'):seen.add(row['ast'])
        if arm=='B' and row['phase']=='timed':
            parent=row['candidate'];state={k:row['mutation'][k] for k in ('mode','body')}
        print(t.task,arm,shape,number,row['phase'],row.get('metrics'),flush=True)
        if row['phase']=='stop':break
        if row['phase']=='timed' and row['iqr']<=.1 and row['metrics']['wall_vs_g0']>=1.03:
            winner=row['candidate'];break
    good=[r for r in history if r['phase']=='timed' and r['iqr']<=.1 and r['metrics']['wall_vs_g0']>1]
    if good:winner=max(good,key=lambda r:r['metrics']['wall_vs_g0'])['candidate']
    with ledger.span('shape_selection',shape=shape,winner=winner):
        result=dict(g0=t.g0,baseline=t.state['candidates'][t.g0]['evaluation'],selected=winner,
                    evaluation=t.state['candidates'][winner]['evaluation'],graphs=all_graphs[winner],
                    history=history,correct_delivery=True,new_candidate=winner!=t.g0,
                    native_reference_repeat_seconds=native_repeat)
        freeze(finalfile,result)
    return result


def run(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']))
    for ref in plan['code']+plan['A_code']+plan['generation_configs']+[plan['model'],plan['F'],plan['source_plan']]:bound(ref)
    offline=read(root/'offline.json')
    if not offline['passed']:raise ValueError('offline gate failed')
    device=verify_assigned_device()
    if device['pci_bus_id']!=cfg['pci']:raise ValueError('wrong PCI')
    freeze(root/'device.json',device)
    ledger=Ledger(root/'cost.jsonl')
    with ledger.instrument():
        for case in plan['cases']:
            task=case['task']
            for arm in case['order']:
                folder=root/task/arm;(folder/'admissions').mkdir(parents=True,exist_ok=True)
                finalfile=folder/('effective-result.json' if arm=='A' else 'result.json')
                if (folder/'recovered-result.json').exists():finalfile=folder/'recovered-result.json'
                elif finalfile.exists() and read(finalfile)['status']=='generation_failed':
                    current=read(generation.RUNS/case['runs'][arm]['run']/'generation.json')
                    if (current['status'] in REPAIR and current['model_calls']<2) or current['status']=='running':
                        finalfile=folder/'recovered-result.json'
                if finalfile.exists():continue
                ledger.context=dict(task=task,arm=arm)
                timer=time.monotonic();submit_unix=time.time()
                with ledger.span('task_end_to_end',task=task,arm=arm) as total:
                    run=case['runs'][arm]['run'];config=bound(case['runs'][arm]['config'])
                    state=generate(folder,task,run,config,ledger)
                    if state['status']!='provisional_pass':
                        freeze(finalfile,dict(status='generation_failed',generation=receipt(generation.RUNS/run/'generation.json'),
                             seconds=time.monotonic()-timer,submit_unix=submit_unix,shapes={s:None for s in case['shapes']}));continue
                    t,entry=frozen(bound(plan['F']),task);t.pci=device['pci_bus_id'];t.out=folder
                    t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_task_arm']
                    try:manifest=handoff(t,folder,run,arm,ledger)
                    except ValueError as exc:
                        if not (folder/'handoff/rejected.json').exists():raise
                        freeze(finalfile,dict(status='handoff_failed',error=str(exc),
                               seconds=time.monotonic()-timer,submit_unix=submit_unix,shapes={s:None for s in case['shapes']}));continue
                    if [t.dims[s] for s in case['shapes']]!=case['dims']:raise ValueError('random geometry drift')
                    results={}
                    for shape in case['shapes']:
                        if time.monotonic()-timer>cfg['max_seconds_per_task_arm']:raise TimeoutError('task arm limit')
                        results[shape]=optimize(t,folder,shape,arm,manifest,ledger,cfg)
                    freeze(finalfile,dict(status='delivered',generation=receipt(generation.RUNS/run/'generation.json'),
                        manifest=receipt(folder/'delivery.json'),shapes=results,seconds=time.monotonic()-timer,
                        submit_unix=submit_unix,decision_unix=time.time(),cache_state='see cost.jsonl'))
            confirm_task(root,case,plan,cfg,ledger)


def confirm_task(root,case,plan,cfg,ledger):
    """External research costs, performed after both complete task decisions."""
    task=case['task'];folder=root/task/'comparison';(folder/'admissions').mkdir(parents=True,exist_ok=True)
    finalfile=folder/'result.json'
    if finalfile.exists() and read(finalfile)['status']!='complete':finalfile=folder/'recovered-result.json'
    if finalfile.exists():return
    runs={a:read(root/task/a/('recovered-result.json' if (root/task/a/'recovered-result.json').exists() else
                            ('effective-result.json' if a=='A' else 'result.json'))) for a in ('A','B')}
    if any(r['status']!='delivered' for r in runs.values()):
        freeze(finalfile,dict(status='missing_arm',time_condition=False,ceiling_shapes=[]));return
    with ledger.span('external_F_and_independent_confirmation',task=task):
        t,entry=frozen(bound(plan['F']),task);t.out=folder;t.pci=verify_assigned_device()['pci_bus_id']
        manifest=read(bound(runs['B']['manifest']));t.g0=manifest['candidate'];t.parent=t.store.load(t.g0)
        t.base=read(bound(manifest['baseline']));t.state['spec']['baseline']=manifest['baseline']
        t.state['candidates']={t.g0:dict(evaluation=manifest['baseline'])}
        t.state['started']=time.time();t.state['spec']['limits']['wall']=7200
        F=entry['final'];fp,fr,fg=t.measure(folder,'F',F)
        if fr['status']!='provisional_pass' or fg!=entry['expected']:raise ValueError('F identity/quality drift')
        decisions={};ceiling=[];equivalent=[]
        for shape in case['shapes']:
            t.target=shape;a=runs['A']['shapes'][shape];b=runs['B']['shapes'][shape]
            for row in (a,b):t.state['candidates'][row['selected']]=dict(evaluation=row['evaluation'])
            pairs={}
            # Necessary final A/B windows support the preregistered 3% equivalence criterion.
            for label,other,other_graph in [('A',a['selected'],a['graphs']),('F',F,fg)]:
                cid=b['selected']
                if other_graph[shape]==b['graphs'][shape]:pairs[label]=dict(status='same_graph');continue
                screen=checked_pair(t,folder/(shape+'-'+label),'pre',other,cid)
                val=screen['summary']['shapes'][shape];record=dict(screen=screen,status='screen_only')
                promising=val['speedup']>=1.03 and all(val[s]['relative_iqr']<=.1 for s in ('reference','candidate'))
                near_A=label=='A' and 1/val['speedup']<=1.03 and all(val[s]['relative_iqr']<=.1 for s in ('reference','candidate'))
                if promising or near_A:
                    independent=check(t,folder/(shape+'-'+label)/'independent',other,cid)
                    verdict=compare(independent,other,cid,shape,t.pci)
                    record.update(status=verdict['status'],independent=independent,verdict=verdict)
                pairs[label]=record
            if b['new_candidate'] and all(pairs[k]['status']=='gain' for k in ('A','F')):ceiling.append(shape)
            decision=pairs['A'];equal=False
            if decision['status']=='same_graph':equal=True
            elif 'independent' in decision:
                d=decision['independent']['decision']
                equal=(all(g['stable'] and g['min_gain']<=.03 for g in d['gates']) and
                       all(1/s<=1.03 for s in decision['verdict']['speedups']) and
                       all(i<=.1 for i in decision['verdict']['relative_iqrs']))
            if equal:equivalent.append(shape)
            decisions[shape]=dict(pairs=pairs,A=a['selected'],B=b['selected'],F=F)
        freeze(finalfile,dict(status='complete',F=F,F_evaluation=fp,shapes=decisions,
               ceiling_shapes=ceiling,equivalent_shapes=equivalent,formal_performance_eligible=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    cli.add_argument('--prepare',type=Path);cli.add_argument('--source-plan',type=Path)
    args=cli.parse_args()
    if args.prepare:prepare(args.root.resolve(),args.prepare.resolve(),args.source_plan.resolve())
    else:run(args.root.resolve())
