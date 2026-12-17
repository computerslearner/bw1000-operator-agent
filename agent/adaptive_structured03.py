"""Adaptive-03 configurable shape-transfer development run."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from agent.advisor import Advisor
from agent.body_acceptance import start as start_reference
from agent.generation import read
from agent.matrix_sweep import freeze as record,frozen,source
from agent.source_scoring import bound,receipt
from agent.study_search import apply
from agent.v2_suite import CONFIG,service
from runner.contract import ROOT
from runner.device import verify_assigned_device

if __package__:
    from . import adaptive_decisions as decisions,adaptive_development as engine,adaptive_scope as scope,adaptive_policy as dedup
    from .cooperative_cost import Ledger,handoff_key
else:
    import adaptive_decisions as decisions,adaptive_development as engine,adaptive_scope as scope,adaptive_policy as dedup
    from cooperative_cost import Ledger,handoff_key


def historical_identity(row,manifest):
    """CPU-only provenance audit in the original validation binding, never a GPU score.

    require_delivery intentionally requires its validation PCI. A fresh score below is
    separately bound to the live new trial card; this child cannot change that binding.
    """
    state=read(bound(manifest['generation']));pci=state['validation_pci']
    mapping=read(ROOT/'env/device_mapping.json')['devices'];device=next(v for v in mapping if v['pci_bus_id']==pci)
    env=os.environ.copy();env.update(HLK_DEVICE_PCI=pci,HLK_DEVICE_INDEX=str(device['runtime_index']),HIP_VISIBLE_DEVICES=str(device['runtime_index']))
    code='import json,sys; import adaptive_development as e; e.source_identity(json.loads(sys.argv[1]),json.loads(sys.argv[2]))'
    subprocess.run([sys.executable,'-c',code,json.dumps(row),json.dumps(manifest)],env=env,check=True,timeout=60)


def prepare(root,config):
    cfg=read(config);origin=ROOT/cfg['g0_origin'];history_origin=ROOT/cfg['history_origin'];release_path=ROOT/cfg['release']
    prior=read(history_origin/'plan.json');registry=read(release_path)
    configured_registry=json.dumps({s['task']:[s['shape'],s['dims']] for s in sorted(cfg['cases'],key=lambda v:v['task'])},sort_keys=True,separators=(',',':'))
    os.environ['HLK_ADAPTIVE_TARGETS']=configured_registry
    root.mkdir(parents=True,exist_ok=True)
    rows=[]
    for spec in cfg['cases']:
        task,shape,dims=spec['task'],spec['shape'],spec['dims']
        dedup.require(task,shape,dims)
        entry=registry['tasks'][task]
        if entry['dims'].get(shape)!=dims:raise ValueError('shape registry dimensions differ')
        if spec.get('axes') not in (['M','N'],['M','N','K']):raise ValueError('axis binding missing')
        delivery=origin/task/'A'/'delivery.json';manifest=read(delivery)
        g0=manifest['candidate']
        base=next(v for v in prior['cases'] if v['task']==task)
        row=dict(base,shape=shape,dims=dims,axes=spec.get('axes'),fallback=spec.get('fallback'),g0=g0,
                 manifest=receipt(delivery),A=base['A'],F=entry['final'],shape_registry=receipt(release_path))
        historical_identity(dict(base,g0=g0),manifest)
        rows.append(row)
    registry=scope.canonical_registry_json(json.dumps({r['task']:[r['shape'],r['dims']] for r in sorted(rows,key=lambda v:v['task'])},sort_keys=True,separators=(',',':')))
    registry_sha256=__import__('hashlib').sha256(registry.encode()).hexdigest()
    names=('adaptive_structured03','adaptive_decisions','adaptive_development','adaptive_offline_edits',
           'adaptive_scope','adaptive_policy','cooperative_cost','cooperative_edit','raw_last','raw_smoke','raw_edit','raw_search','raw_verify',
           'adaptive03_offline','adaptive03_results')
    record(root/'plan.json',dict(config=receipt(config),g0_origin=receipt(origin/'plan.json'),history_origin=receipt(history_origin/'plan.json'),
       shape_registry=receipt(release_path),cases=rows,release=receipt(release_path),model=receipt(CONFIG),code=[receipt(Path(__file__).with_name(n+'.py')) for n in names],
       kind='three-point structured development only',formal_performance_eligible=False,
       target_registry_json=registry,target_registry_sha256=registry_sha256,
       max_new_requests=6,max_proposals=2,
        history_source='adaptive-02 responses replayed separately; cooperative task-level manifest and release shape registry bind new targets'))


def ask(work,packet,cfg,task):
    options=packet['_options'];wire={k:v for k,v in packet.items() if k!='_options'}
    contract=decisions.schema(task,options)
    model=dict(read(CONFIG)['model'],**{k:cfg[k] for k in ('max_tokens','thinking_token_budget','temperature')},compact_vllm_json=True)
    advisor=Advisor(model,system=decisions.SYSTEM,response_schema=contract)
    request=advisor.request_data(wire)
    if request.get('structured_outputs',{}).get('json')!=contract:raise ValueError('sent schema/consumer drift')
    if (work/'request.json').exists():
        state=read(work/'request-state.json')
        if state['status'] not in ('parsed','invalid_response'):raise RuntimeError('unknown dispatched request; never resend')
        if read(work/'request.json')!=request:raise ValueError('request input drift on resume')
        for k in ('request','response'):
            if receipt(work/(k+'.json'))['sha256']!=state[k+'_sha256']:raise ValueError('request/response changed')
        value=advisor.parse_response((work/'response.json').read_bytes(),(work/'request.json').stat().st_size)[0]
    else:
        with service(CONFIG,str(work)):value=advisor.propose(wire,work,600)[0]
    return decisions.wire_consume(task,value,options)


def packet_for(t,raw,parent,facts,history):
    task=t.task;shape=t.target;dims=t.dims[shape]
    options=decisions.options(task,shape,dims,facts,[decisions.decision_key(v['decision']) for v in history if v.get('decision')])
    return dict(task=task,target=shape,dims=dims,parent_id=parent,g0_id=t.g0,
       _options=options,choice_columns=['strategy',*decisions.PARAMS[task]],
       legal_choices={k:[v['strategy'],*v['parameters'].values()] for k,v in options.items()},hardware=facts,
       transformation_semantics=dict(mmac_tiled='actual G0 host tiles, launch and optionally its K-loop pipeline; FP32 accumulator',
         row_cache='all N inputs cached in FP32 for full-row mean, centered variance and affine output',
         chunk_reload='actual G0 chunked FP32 mean/centered variance and affine, matching tile and launch',
         rows_parallel='rows x tile fragment; separate per-row dim=1 parallel reduction, one write per row'),
       constraints=['Wave64, LDS upper bound <= device limit','row_cache tile=N',
         'rows_parallel threads>=64*rows; tile divisible by threads/rows; grid>=CU',
         'MatMul tile multiple16, bounded per-thread fragment; stages1 serial or2 pipeline'],
       feedback=decisions.feedback(history,parent,t.g0),
       tried_decisions=[decisions.decision_key(v['decision']) for v in history if v.get('decision')],
       source_facts=dict(source_sha256=t.base['source_hash'],abi=engine.editing.raw_last.mapping(raw,task),
                         math=engine.editing.raw_smoke.SEMANTICS[task]),
       no_freeform_source=True)


def reference_with_diagnostics(t,device,folder,shape):
    """Keep failed platform reports and retry in a distinct stage directory."""
    import json as _json
    stage=folder/'G0'/'g0.stage.json'
    work=folder/'G0'
    if stage.exists():
        data=_json.loads(stage.read_text())
        report=data.get('result',{}).get('report')
        if report:
            try:old=read(bound({'path':report,'sha256':data['result']['report_sha256']}))
            except Exception:old=None
            if old and old.get('status')=='platform_error':
                work=folder/'G0-retry'
                index=2
                while (work/'g0.stage.json').exists():
                    work=folder/f'G0-retry{index}';index+=1
    try:
        start_reference(t,device,work)
    except KeyError as error:
        stage_file=work/'g0.stage.json'
        detail='worker report missing required field '+str(error)
        if stage_file.exists():detail+='; preserved stage='+str(stage_file)
        raise RuntimeError('G0 reference startup/platform failure for '+shape+': '+detail) from error


def budget(root):
    count=len(list(root.glob('*/*/request.json')))
    if count>6:raise ValueError('global request limit exceeded')
    return count


def evaluate(t,work,row,mutation,graphs,packages,graph_seen,binding,source_seen,ledger):
    text=mutation['source'];key=dedup.source_key(text,binding,t.task,t.target,t.dims[t.target])
    row.update(mutation={k:v for k,v in mutation.items() if k!='source'},source_key=key,phase='rendered')
    if key in source_seen:
        row.update(phase='source_duplicate',duplicate_of=source_seen[key]);return
    cid=apply(t,row['parent'],source(t,row['parent']),text);row['candidate']=cid;source_seen[key]=cid
    try:proof,report,actual,pkg=engine.measure(t,work,'candidate',cid,ledger)
    except RuntimeError:
        log=work/'candidate-1'/('compile-'+cid)/'process.log'
        if not log.exists() or b'Traceback' not in log.read_bytes():raise
        from optimization.matrix_proposal import compiler_error
        row.update(phase='compile',error=compiler_error(log.read_text(errors='replace')),log=receipt(log));return
    row['evaluation']=proof
    if report['status']!='provisional_pass':
        row.update(phase='correctness',numeric_examples=[{k:c[k] for k in ('shape_id','reason','max_abs_error','bad_element_count') if k in c}
                    for c in report['correctness']['cases'] if c['status']!='provisional_pass'][:2]);return
    if any(actual[s]!=graphs[t.g0][s] for s in t.dims if s!=t.target):
        row.update(phase='scope',error='non-target device graph changed');return
    graphs[cid]=actual;packages[cid]=pkg
    gp=read(pkg)['cases']['x'.join(map(str,t.dims[t.target]))]['graph'];gkey=dedup.graph_key(gp)
    if gkey in graph_seen:
        row.update(phase='graph_duplicate',duplicate_of=graph_seen[gkey]);return
    graph_seen[gkey]=cid
    trial=engine.paired(t,work,'vs-parent',row['parent'],cid,ledger)
    v=trial['summary']['shapes'][t.target]
    row.update(phase='timed',pair=trial,metrics=dict(wall_vs_parent=v['speedup'],kernel_us=None,
               lds_bytes=[c['shared'] for c in gp['calls']]),iqr=max(v[k]['relative_iqr'] for k in ('reference','candidate')))


def case(root,spec,plan,cfg,ledger):
    task,shape=spec['task'],spec['shape'];folder=root/task
    folder.mkdir(exist_ok=True);(folder/'admissions').mkdir(exist_ok=True)
    if (folder/'result.json').exists():return
    manifest=read(bound(spec['manifest']));historical_identity(spec,manifest)
    t,entry=frozen(bound(plan['release']),task);t.target=shape;t.out=folder
    device=verify_assigned_device();t.pci=device['pci_bus_id'];t.g0=spec['g0'];t.parent=t.store.load(t.g0)
    t.base=read(bound(manifest['baseline']));t.state['started']=time.time()
    t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape'];t.state['spec']['baseline']=manifest['baseline']
    t.state['candidates']={t.g0:dict(evaluation=manifest['baseline'])}
    raw=source(t,t.g0);started=time.monotonic();graphs={};packages={};reports={}
    with scope.ScopedContainers(task,shape):
        # Fresh reference initialization supports an entirely new card without mixing old timing.
        with ledger.span('fresh_G0_reference'):
            reference_with_diagnostics(t,device,folder,shape);engine.check_scope(t.base,shape)
        proof=t.state['candidates'][t.g0]['evaluation'];pkg,gg=engine.package(t,t.g0,t.base)
        if gg!=manifest['graphs']:raise ValueError('actual G0 graphs differ from delivery')
        reports['G0']=proof;graphs[t.g0]=gg;packages[t.g0]=pkg
        for name,cid in [('A',spec['A']),('F',entry['final'])]:
            if cid in packages:reports[name]=t.state['candidates'][cid]['evaluation'];continue
            proof,score,gg,pkg=engine.measure(t,folder,name,cid,ledger)
            if score['status']!='provisional_pass':raise ValueError('external reference correctness failed')
            if name=='F' and gg!=entry['expected']:raise ValueError('external F implementation graph differs')
            reports[name]=proof;graphs[cid]=gg;packages[cid]=pkg
        binding=handoff_key(t.base,t.base['source_hash'],t.parent.manifest_sha256,receipt(packages[t.g0]))
        binding['scoring_scope']=dict(task=task,shape=shape,bootstrap=receipt(Path(scope.__file__)))
        record(folder/'identities.json',dict(source=spec,device=device,reports=reports,binding=binding))
        parent=t.g0;history=[];decisions_seen=set()
        source_seen={dedup.source_key(raw,binding,task,shape,spec['dims']):t.g0}
        gp=read(packages[t.g0])['cases']['x'.join(map(str,spec['dims']))]['graph']
        graph_seen={dedup.graph_key(gp):t.g0}
        for number in (1,2):
            work=folder/str(number);work.mkdir(exist_ok=True)
            facts,_=engine.hardware(t,parent,packages[parent],work,ledger)
            packet=packet_for(t,raw,parent,facts,history)
            if (work/'turn.json').exists():
                row=read(work/'turn.json')
                if row['parent']!=parent:raise ValueError('stored parent lineage changed')
                if (work/'request.json').exists():
                    try:restored=ask(work,packet,cfg,task)
                    except (ValueError,SyntaxError):
                        if row['phase']!='decision_rejected':raise
                    else:
                        if row.get('decision')!=restored:raise ValueError('stored decision differs from original response')
                if row.get('decision'):decisions_seen.add(decisions.decision_key(row['decision']))
                if row.get('source_key'):source_seen[row['source_key']]=row.get('candidate',row.get('duplicate_of'))
                if row.get('evaluation'):
                    score=read(bound(row['evaluation']));engine.check_scope(score,shape)
                    if score['status']=='provisional_pass':
                        cid=row['candidate'];t.state['candidates'][cid]=dict(evaluation=row['evaluation'])
                        pkg,gg=engine.package(t,cid,score);packages[cid]=pkg;graphs[cid]=gg
                        gp=read(pkg)['cases']['x'.join(map(str,spec['dims']))]['graph'];graph_seen[dedup.graph_key(gp)]=cid
                if row.get('selected_as_parent'):parent=row['candidate']
                history.append(row)
                if row['phase'] in ('stop','source_duplicate','graph_duplicate','decision_duplicate','unknown_request'):break
                continue
            row=dict(round=number,parent=parent,phase='decision',hardware=facts)
            try:
                if budget(root)>=cfg['max_total_new_requests']:raise ValueError('no batch request budget remains')
                if len(list(folder.glob('*/request.json')))>=cfg['max_requests_per_shape']:raise ValueError('per-shape request limit')
                row.update(source_origin='new_structured_model_decision',new_model_calls=1)
                with ledger.span('model_wait_and_request',number=number,parent=parent):decision=ask(work,packet,cfg,task)
                row['decision']=decision;key=decisions.decision_key(decision)
                if key in decisions_seen:row.update(phase='decision_duplicate',error='same strategy and parameters')
                else:
                    decisions_seen.add(key)
                    mutation=decisions.render(raw,task,shape,spec['dims'],decision,facts,t.base['source_hash'])
                    if mutation is None:row['phase']='stop'
                    else:
                        with ledger.span('proposal_evaluation',number=number):
                            evaluate(t,work,row,mutation,graphs,packages,graph_seen,binding,source_seen,ledger)
                        if row['phase']=='timed' and row['metrics']['wall_vs_parent']>=1.03 and row['iqr']<=.1:
                            parent=row['candidate'];row['selected_as_parent']=True
            except (ValueError,SyntaxError) as error:row.update(phase='decision_rejected',error=str(error)[:400])
            except RuntimeError as error:
                state=read(work/'request-state.json') if (work/'request-state.json').exists() else {}
                if state.get('status') not in ('parsed','invalid_response') and state:
                    row.update(phase='unknown_request',error=str(error)[:300])
                else:raise
            record(work/'turn.json',row);history.append(row)
            print(task,number,row['phase'],row.get('metrics'),row.get('error'),flush=True)
            if row['phase'] in ('stop','source_duplicate','graph_duplicate','decision_duplicate','unknown_request'):break
        main_seconds=time.monotonic()-started;comparisons={};second_comparisons={}
        opponents=[('G0',t.g0),('A',spec['A']),('F',entry['final'])]
        first=history[0]
        if first.get('candidate') in graphs:
            opponents.insert(0,('round1',first['candidate']))
        compared={}
        for h in history:
            if h.get('pair'):compared[(graphs[h['parent']][shape],graphs[h['candidate']][shape])]=dict(screen=h['pair'],label='proposal_vs_parent')
        def compare_candidate(cid,label):
            output={}
            for name,other in opponents:
                if graphs[other][shape]==graphs[cid][shape]:output[name]=dict(status='same_graph',a=other,b=cid);continue
                key=(graphs[other][shape],graphs[cid][shape])
                if key in compared:
                    value=dict(compared[key],a=other,b=cid,reused_same_graph_pair=True)
                    screen=value['screen']
                else:
                    screen=engine.paired(t,folder/(name+'-'+label),'screen-pre',other,cid,ledger)
                    value=dict(a=other,b=cid,screen=screen)
                v=screen['summary']['shapes'][shape]
                if 'independent' not in value:
                    value['status']='not_better'
                    if cid!=t.g0 and v['speedup']>=1.03 and all(v[k]['relative_iqr']<=.1 for k in ('candidate','reference')):
                        ind=engine.independent(t,folder/(name+'-'+label)/'independent',other,cid,ledger)
                        value.update(independent=ind,status=ind['decision']['shapes'][shape]['status'])
                compared[key]=value;output[name]=value
            return output
        second=history[-1]
        if second['round']==2 and second.get('candidate') in graphs:
            second_comparisons=compare_candidate(second['candidate'],'round2')
        comparisons=compare_candidate(parent,'final')
        # Parent selection is screening only; any claimed winner needs its independent G0 confirmation.
        g0=comparisons.get('G0',{})
        if g0.get('status')=='reused_same_graph_opponents':g0=comparisons[g0['from_name']]
        confirmed=parent!=t.g0 and g0.get('status')=='gain'
        record(folder/'result.json',dict(task=task,shape=shape,history=history,screen_selected=parent,
             selected=parent if confirmed else t.g0,evaluation=t.state['candidates'][parent if confirmed else t.g0]['evaluation'],
             comparisons=comparisons,round2_comparisons=second_comparisons,main_active_seconds=main_seconds,including_confirmation_seconds=time.monotonic()-started,
             final_is_independently_confirmed=confirmed,source=spec,baseline_reports=reports,production_changed=False,status='complete'))


def run(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']))
    registry=plan['target_registry_json'];
    if __import__('hashlib').sha256(registry.encode()).hexdigest()!=plan['target_registry_sha256']:raise ValueError('target registry hash changed')
    os.environ['HLK_ADAPTIVE_TARGETS']=registry
    for ref in plan['code']+[plan['release'],plan['model']]:bound(ref)
    if not read(root/'offline.json')['passed']:raise ValueError('offline checks missing')
    device=verify_assigned_device();record(root/'device.json',dict(device,target_registry_json=registry,target_registry_sha256=plan['target_registry_sha256']))
    ledger=Ledger(root/'cost.jsonl')
    with ledger.instrument():
        for spec in plan['cases']:
            ledger.context=dict(task=spec['task'],shape=spec['shape'])
            with ledger.span('development_point'):case(root,spec,plan,cfg,ledger)
    budget(root)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--prepare',type=Path)
    args=cli.parse_args()
    if args.prepare:prepare(args.root.resolve(),args.prepare.resolve())
    else:run(args.root.resolve())
