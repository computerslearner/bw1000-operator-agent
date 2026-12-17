"""Three-point adaptive development run. At most six actual requests, no generation."""
import argparse
import ast
import base64
import collections
import json
import re
import subprocess
import time
from pathlib import Path

from agent.advisor import Advisor
from agent.generation import read
from agent.matrix_sweep import freeze,frozen,source
from agent.source_scoring import bound,receipt,stage,pair
from agent.study_search import apply
from agent.v2_suite import CONFIG,admitted,service
from agent.backend import comparison_summary
from optimization.device_worker import CACHE
from optimization.jobs import device_slot
from optimization.shape_gates import assess_windows
from agent.schedule_search import fingerprints
from runner.contract import ROOT
from runner.device import verify_assigned_device

if __package__:
    from . import adaptive_scope as scope, adaptive_policy as policy, cooperative_edit as editing
    from .cooperative_cost import Ledger,handoff_key
else:
    import adaptive_scope as scope,adaptive_policy as policy,cooperative_edit as editing
    from cooperative_cost import Ledger,handoff_key


def source_identity(row,manifest):
    from agent.generation_evidence import require_delivery
    state=read(bound(manifest['generation']));proof=require_delivery(state,independent=True)
    if state['task']!=row['task'] or state['origin']!='model':raise ValueError('not a genuine standard generation')
    report=read(bound(manifest['baseline']));raw=Path(report['source_path']).read_bytes()
    import hashlib
    if (report['source_candidate_id']!=manifest['candidate'] or report['source_hash']!=hashlib.sha256(raw).hexdigest()
            or manifest['binding']['source_hash']!=report['source_hash'] or not proof):
        raise ValueError('G0 delivery binding mismatch')
    return state


def prepare(root,config):
    cfg=read(config);origin=ROOT/cfg['origin'];root.mkdir(parents=True,exist_ok=True)
    planpath=root/'plan.json'
    if planpath.exists():
        p=read(planpath)
        if p['config']!=receipt(config):raise ValueError('configuration drift')
        for ref in p['code']:bound(ref)
        return
    old=read(origin/'plan.json');rows=[]
    for task,shape,dims in cfg['cases']:
        policy.require(task,shape,dims)
        folder=origin/task/'A';manifest=read(folder/'delivery.json')
        result=read(folder/shape/'effective-result.json')
        row=dict(task=task,shape=shape,dims=dims,g0=manifest['candidate'],A=result['selected'],
             manifest=receipt(folder/'delivery.json'),A_result=receipt(folder/shape/'effective-result.json'))
        source_identity(row,manifest)
        if result['g0']!=row['g0']:raise ValueError('old A did not optimize this G0')
        rows.append(row)
    code=[receipt(Path(__file__).with_name(n+'.py')) for n in
          ('adaptive_development','adaptive_scope','adaptive_policy','cooperative_edit','cooperative_cost',
           'raw_last','raw_smoke','raw_edit','raw_search','raw_verify')]
    freeze(planpath,dict(config=receipt(config),cases=rows,release=old['F'],model=receipt(CONFIG),code=code,
          old_costs=dict(actual_calls=6,effective_calls=5,input_tokens=11191,output_tokens=5908,
                         thinking_in_output=2298,request_seconds=352.70),kind='development_only'))


def check_scope(report,shape):
    actual=[r['shape_id'] for r in report.get('timing',{}).get('shapes',[])]
    if any(s!=shape for s in actual):raise ValueError('out-of-scope shape performance measured')
    if report['status']=='provisional_pass' and actual!=[shape]:raise ValueError('target timing missing')
    marker=report.get('timing_scope',{})
    if marker.get('authorized_shape')!=shape or marker.get('measured')!=actual:
        raise ValueError('scorer scope proof missing')


def package(t,cid,report):
    file,=[f for f in CACHE.glob('*/'+cid+'.json') if receipt(f)['sha256']==report['device_packages'][cid]]
    return file,fingerprints(read(file)['cases'],t.dims)


def measure(t,work,label,cid,ledger):
    args=['--task',t.task,'--scope','all','--candidate-id',cid]
    for k,v in t.base['plan'].items():args+=['--'+k,str(v)]
    with ledger.span('compile_contract_validation_and_target_timing',candidate=cid,label=label):
        with admitted(t.out,t.pci),device_slot(wait_seconds=60) as slot:
            proof,data=stage(t.state,work,label,'runner.evaluate',args,[cid],slot)
    proof=receipt(proof)
    check_scope(data,t.target)
    if any(data[k]!=t.base[k] for k in ('inputs','device','scoring_image','scorer_memory','task_hash',
              'timing_protocol_id','launch_binding','plan','shape_set_sha256','tolerance_record')):
        raise ValueError('evaluation binding changed')
    file,graphs=package(t,cid,data)
    if data['status']=='provisional_pass':
        if [r['case_id'] for r in data['correctness']['cases']]!=[r['case_id'] for r in t.base['correctness']['cases']]:
            raise ValueError('contract correctness coverage differs')
        t.state['candidates'][cid]=dict(evaluation=proof)
    return proof,data,graphs,file


def paired(t,work,label,a,b,ledger):
    with ledger.span('target_paired_timing',left=a,right=b,label=label):
        with admitted(t.out,t.pci),device_slot(wait_seconds=60) as slot:
            proof,summary=pair(t.state,work,label,a,b,slot,shape=t.target)
    r=read(bound(proof))
    if ([x['source_candidate_id'] for x in r['input_reports']]!=[a,b] or r['device']!=t.base['device']
            or set(summary['shapes'])!={t.target} or r['cpu_affinity']!=[16]):raise ValueError('pair binding/scope drift')
    return dict(label=label,report=proof,summary=summary)


def independent(t,work,a,b,ledger):
    runs=[paired(t,work,k,a,a,ledger) for k in ('control-1','control-2')]
    runs += [paired(t,work,k,a,b,ledger) for k in ('screen','confirm-1','confirm-2')]
    return dict(a=a,b=b,runs=runs,decision=assess_windows(runs,[t.target]))


def hardware(t,cid,pkg,work,ledger):
    g=read(pkg)['cases']['x'.join(map(str,t.dims[t.target]))]['graph']
    facts=dict(target='gfx936',wave=64,cu=80,lds_limit=65536,
               launch=dict(calls=[{k:c[k] for k in ('grid','block','shared')} for c in g['calls']],
                           workspace_count=len(g['workspace'])),static_mmac=dict(status='unknown'),
               kernel_us=None,occupancy=None,dram_bytes=None)
    if t.task=='matmul_v1':
        temp=work/'static';temp.mkdir(exist_ok=True)
        with ledger.span('static_instruction_inspection',candidate=cid):
            try:
                ops=collections.Counter()
                for i,b in enumerate(g['binaries']):
                    f=temp/(str(i)+'.hsaco');f.write_bytes(base64.b64decode(b))
                    log=subprocess.run(['/opt/dtk/llvm/bin/dccobjdump','--show-sass','--inputs='+str(f.resolve())],
                                       cwd=temp,capture_output=True,timeout=30)
                    if log.returncode:raise ValueError('disassembler failed')
                    isa=Path(str(f)+'-sass.ISA').read_text()
                    if not re.search(r'\bv_\w+',isa):raise ValueError('no valid ISA')
                    ops.update(re.findall(r'\bv_mmac\w*',isa))
                facts['static_mmac']=dict(status='present' if ops else 'absent',opcodes=dict(ops),
                                         interpretation='static occurrence only; dynamic count unknown')
            except (OSError,ValueError,subprocess.TimeoutExpired) as e:
                facts['static_mmac']=dict(status='unknown',reason=type(e).__name__)
    return facts,g


def ask(work,packet,cfg,number):
    contract=policy.schema();model=dict(read(CONFIG)['model'],max_tokens=cfg['max_tokens_first' if number==1 else 'max_tokens_second'],
         thinking_token_budget=cfg['thinking_token_budget'],temperature=cfg['temperature'],compact_vllm_json=True)
    advisor=Advisor(model,system=policy.SYSTEM,response_schema=contract)
    sent=advisor.request_data(packet)
    if sent.get('structured_outputs',{}).get('json')!=contract:raise ValueError('sent schema differs from consumer contract')
    if (work/'request.json').exists():
        state=read(work/'request-state.json')
        if state['status'] not in ('parsed','invalid_response') or read(work/'request.json')!=sent:
            raise RuntimeError('unknown or changed request, no redispatch')
        for k in ('request','response'):
            if receipt(work/(k+'.json'))['sha256']!=state[k+'_sha256']:raise ValueError('model evidence drift')
        value=advisor.parse_response((work/'response.json').read_bytes(),(work/'request.json').stat().st_size)[0]
    else:
        with service(CONFIG,str(work)):value=advisor.propose(packet,work,600)[0]
    return policy.consume(value)


def case(root,row,plan,cfg,ledger):
    task,shape=row['task'],row['shape'];policy.require(task,shape,row['dims'])
    folder=root/task;folder.mkdir(exist_ok=True);(folder/'admissions').mkdir(exist_ok=True)
    if (folder/'result.json').exists():return
    manifest=read(bound(row['manifest']));source_identity(row,manifest)
    t,entry=frozen(bound(plan['release']),task);t.target=shape;t.out=folder;t.pci=verify_assigned_device()['pci_bus_id']
    t.g0=row['g0'];t.parent=t.store.load(t.g0);t.base=read(bound(manifest['baseline']))
    t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg['max_seconds_per_shape']
    t.state['spec']['baseline']=manifest['baseline'];t.state['candidates']={t.g0:dict(evaluation=manifest['baseline'])}
    raw=source(t,t.g0);start=time.monotonic()
    report_refs={};graphs={};packages={}
    with scope.ScopedContainers(task,shape):
        # First remeasurement binds the whole candidate/input contract to this run and physical card.
        for name,cid in [('G0',t.g0),('A',row['A']),('F',entry['final'])]:
            if cid in packages:
                report_refs[name]=t.state['candidates'][cid]['evaluation'];continue
            proof,report,gg,pkg=measure(t,folder,name,cid,ledger)
            if report['status']!='provisional_pass':raise ValueError('reference failed full correctness')
            report_refs[name]=proof;graphs[cid]=gg;packages[cid]=pkg
            if name=='G0':
                if gg!=manifest['graphs']:raise ValueError('original G0 graphs changed')
                t.base=report;t.state['spec']['baseline']=proof
            if name=='F' and gg!=entry['expected']:raise ValueError('strong delivery graphs changed')
        original=graphs[t.g0]
        binding=handoff_key(t.base,t.base['source_hash'],t.parent.manifest_sha256,receipt(packages[t.g0]))
        binding['scoring_scope']=dict(task=task,shape=shape,bootstrap=receipt(Path(scope.__file__)))
        freeze(folder/'identities.json',dict(source=row,device=t.base['device'],reports=report_refs,binding=binding))
        parent=winner=t.g0;state=dict(mode='original',body=editing.core(raw)[1]);history=[]
        source_seen={policy.source_key(raw,binding,task,shape,row['dims']):t.g0}
        graph_seen={policy.graph_key(read(packages[t.g0])['cases']['x'.join(map(str,row['dims']))]['graph']):t.g0}
        for number in (1,2):
            work=folder/str(number);work.mkdir(exist_ok=True)
            facts,parent_graph=hardware(t,parent,packages[parent],work,ledger)
            packet=policy.payload(task,shape,row['dims'],raw,state,parent,facts,history)
            packet['canonical_abi']=editing.raw_last.mapping(raw,task)
            # Only host closure context, never duplicate kernel body or expose strong opponent.
            fn=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='build')
            packet['build_context']='\n'.join(ast.unparse(n) for n in fn.body if not isinstance(n,ast.FunctionDef))[:1800]
            if (work/'turn.json').exists():
                result=read(work/'turn.json')
                if result['parent']!=parent:raise ValueError('stored parent lineage differs')
                try:ask(work,packet,cfg,number)
                except (ValueError,SyntaxError):
                    if result['phase']!='parse':raise
                if result.get('source_key'):source_seen[result['source_key']]=result.get('candidate',result.get('duplicate_of'))
                if result.get('evaluation'):
                    report=read(bound(result['evaluation']));check_scope(report,shape)
                    if report['status']=='provisional_pass':
                        cid=result['candidate'];t.state['candidates'][cid]=dict(evaluation=result['evaluation'])
                        pkg,gg=package(t,cid,report);graphs[cid]=gg;packages[cid]=pkg
                        if result['phase']=='timed':
                            gp=read(pkg)['cases']['x'.join(map(str,row['dims']))]['graph'];graph_seen[policy.graph_key(gp)]=cid
                            if result['metrics']['wall_vs_parent']>=1.03 and result['iqr']<=.1:
                                winner=parent=cid;state={k:result['mutation'][k] for k in ('mode','body')}
                history.append(result)
                if result['phase'] in ('stop','source_duplicate','graph_duplicate'):break
                continue
            result=dict(phase='parse',parent=parent,round=number,hardware=facts)
            try:
                with ledger.span('model_wait_and_request',number=number,parent=parent):proposal=ask(work,packet,cfg,number)
                result.update(proposal)
                mutation=editing.edit(raw,task,row['dims'],state,proposal)
                if mutation is None:result['phase']='stop'
                else:
                    result['mutation']={k:v for k,v in mutation.items() if k!='source'}
                    text=mutation['source'];key=policy.source_key(text,binding,task,shape,row['dims']);result['source_key']=key
                    if key in source_seen:
                        result.update(phase='source_duplicate',duplicate_of=source_seen[key])
                    else:
                        cid=apply(t,parent,source(t,parent),text);source_seen[key]=cid;result['candidate']=cid
                        try:proof,report,gg,pkg=measure(t,work,'candidate',cid,ledger)
                        except RuntimeError:
                            log=work/'candidate-1'/('compile-'+cid)/'process.log'
                            if not log.is_file() or b'Traceback' not in log.read_bytes():raise
                            from optimization.matrix_proposal import compiler_error
                            result.update(phase='compile',error=compiler_error(log.read_text(errors='replace')),log=receipt(log))
                        else:
                            result['evaluation']=proof
                            if report['status']!='provisional_pass':
                                result.update(phase='correctness',numeric_examples=[{k:c[k] for k in ('shape_id','reason','max_abs_error','bad_element_count') if k in c}
                                      for c in report['correctness']['cases'] if c['status']!='provisional_pass'][:2])
                            elif any(gg[s]!=original[s] for s in t.dims if s!=shape):result.update(phase='scope',error='non-target device graph changed')
                            else:
                                gp=read(pkg)['cases']['x'.join(map(str,row['dims']))]['graph'];gkey=policy.graph_key(gp)
                                if gkey in graph_seen:result.update(phase='graph_duplicate',duplicate_of=graph_seen[gkey])
                                else:
                                    graph_seen[gkey]=cid;graphs[cid]=gg;packages[cid]=pkg
                                    trial=paired(t,work,'vs-best',winner,cid,ledger);v=trial['summary']['shapes'][shape]
                                    result.update(phase='timed',pair=trial,metrics=dict(wall_vs_parent=v['speedup'],kernel_us=None,
                                             lds_bytes=[c['shared'] for c in gp['calls']]),iqr=max(v[k]['relative_iqr'] for k in ('candidate','reference')))
                                    if v['speedup']>=1.03 and result['iqr']<=.1:
                                        winner=parent=cid;state={k:mutation[k] for k in ('mode','body')}
                                    # A correct slower candidate cannot replace the best parent.
            except (ValueError,SyntaxError) as e:result['error']=str(e)[:350]
            freeze(work/'turn.json',result);history.append(result)
            print(task,number,result['phase'],result.get('metrics'),result.get('error'),flush=True)
            if result['phase'] in ('stop','source_duplicate','graph_duplicate'):break
        optimization_seconds=time.monotonic()-start
        comparisons={}
        if winner!=t.g0:
            for name,other in [('G0',t.g0),('A',row['A']),('F',entry['final'])]:
                if graphs[other][shape]==graphs[winner][shape]:comparisons[name]=dict(status='same_graph');continue
                trial=paired(t,folder/(name+'-final'),'screen-pre',other,winner,ledger);v=trial['summary']['shapes'][shape]
                record=dict(screen=trial,status='not_better')
                if v['speedup']>=1.03 and all(v[k]['relative_iqr']<=.1 for k in ('reference','candidate')):
                    ind=independent(t,folder/(name+'-final')/'independent',other,winner,ledger)
                    record.update(status=ind['decision']['shapes'][shape]['status'],independent=ind)
                comparisons[name]=record
        freeze(folder/'result.json',dict(task=task,shape=shape,source=row,baseline_reports=report_refs,
              history=history,selected=winner,evaluation=t.state['candidates'][winner]['evaluation'],
              comparisons=comparisons,optimization_seconds=optimization_seconds,total_seconds=time.monotonic()-start,
              status='complete',production_changed=False))


def run(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']))
    for r in plan['code']+[plan['model'],plan['release']]:bound(r)
    if not read(root/'offline.json')['passed']:raise ValueError('offline checks not passed')
    dev=verify_assigned_device()
    if dev['pci_bus_id']!=cfg['pci']:raise ValueError('PCI differs from development configuration')
    freeze(root/'device.json',dev);ledger=Ledger(root/'cost.jsonl')
    with ledger.instrument():
        for row in plan['cases']:
            ledger.context=dict(task=row['task'],shape=row['shape'])
            with ledger.span('development_point'):case(root,row,plan,cfg,ledger)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--prepare',type=Path)
    a=cli.parse_args()
    if a.prepare:prepare(a.root.resolve(),a.prepare.resolve())
    else:run(a.root.resolve())
