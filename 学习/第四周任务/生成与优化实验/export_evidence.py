"""Export public three-scale results; leave evaluation inputs and final seeds remote."""
import hashlib
import json
import os
import shutil
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from optimization.candidates import CandidateStore,task_contract_hash
from runner.contract import ROOT

BATCH=ROOT/'learning'/os.environ.get('HLK_LEARNING_BATCH','three-scales')
assert BATCH.parent==ROOT/'learning' and BATCH.name in ('three-scales','harness-improvement')
OUT=BATCH/'public-evidence'


def read(path):return json.loads(Path(path).read_bytes())


def redact(value):
    if isinstance(value,dict):return {k:redact(v) for k,v in value.items() if 'seed' not in k.lower()}
    if isinstance(value,list):return [redact(v) for v in value]
    return value


def write(name,data):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(redact(data),ensure_ascii=False,indent=2)+'\n')


def checks(rows):
    fields={'shape_id','case_id','pattern','status','reason','max_abs_error','bad_element_count',
            'same_input_addresses','old_output_unchanged','tolerance_version','implementation','case','row_normalization'}
    return [{k:v for k,v in row.items() if k in fields} for row in rows]


def search_analysis(work, records, decision):
    """Separate requests, submissions, valid device graphs and final acceptance."""
    messages=read(work/'messages.json') if (work/'messages.json').exists() else []
    def decoded(text):
        try:return json.loads(text)
        except (ValueError,TypeError):return {'error':'Unparseable saved JSON; inspect the original message.'}
    replies={m['tool_call_id']:decoded(m['content']) for m in messages if m['role']=='tool'}
    trace=[];turn=0;reads=0
    for message in messages:
        if message['role']!='assistant':continue
        turn+=1
        for call in message.get('tool_calls',[]):
            name=call['function']['name']
            if name in ('read_evidence_slice','read_evidence_batch','inspect_history_index'):reads+=1
            if name!='validate_and_test_patch':continue
            args=decoded(call['function']['arguments']);out=replies.get(call['id'],{})
            cid=out.get('candidate_id');record=records.get(cid,{})
            trace.append({'submission':len(trace)+1,'model_request':turn,'parent_id':args.get('parent_id'),
                'candidate_id':cid,'hypothesis':args.get('hypothesis'),'affected_shapes':args.get('affected_shapes'),
                'passed':out.get('passed'),'error':out.get('error'),'failure':out.get('failure'),
                'comparison':{k:v for k,v in record.get('comparison',{}).items() if k!='windows'},
                'equivalent_to':record.get('equivalent_to'),'change_feedback':record.get('change_feedback')})
    original=decision.get('original')
    if original is None and (work/'experiment.json').exists():original=read(work/'experiment.json')['source']
    def identity(record):
        return record.get('execution_identity') or json.dumps(record.get('graph_sha256'),sort_keys=True)
    seen={identity(records[original])} if original in records else set()
    distinct=[]
    for cid,record in records.items():
        if cid==original or not record.get('passed'):continue
        key=identity(record)
        if key not in seen:distinct.append(cid);seen.add(key)
    valid_turns=[r['model_request'] for r in trace if r['candidate_id'] in distinct]
    return {'proposal_trace':trace,'metrics':{'registered_candidates':sum(cid!=original for cid in records),
        'submission_attempts':len(read(work/'submissions.json')) if (work/'submissions.json').exists() else len(trace),
        'correct_candidates':sum(cid!=original and r.get('passed',False) for cid,r in records.items()),
        'distinct_correct_device_graphs_excluding_G0':len(distinct),'evidence_read_tools':reads,
        'first_proposal_request':trace[0]['model_request'] if trace else None,
        'first_distinct_correct_candidate_request':min(valid_turns) if valid_turns else None,
        'adopted_gain_targets':sum(v==['gain']*3 for v in decision.get('classification',{}).values())
            if decision.get('adopted') and decision['adopted']!=original else 0,
        'note':'One independent search per arm/task; device graphs are exact exported identities, not semantic equivalence.'}}


def main():
    state=read(BATCH/'batch-state.json')
    assert state['status'] in ('completed','completed_with_missing','paused_by_user'),'Only completed or explicitly paused observations may be exported'
    OUT.mkdir(exist_ok=True)
    summary={'protocol':read(BATCH/'protocol.json'),'batch':state,'tasks':{}}
    for run_name,phase in state['tasks'].items():
        task=phase.get('task_key',run_name)
        work=BATCH/'optimization'/run_name
        generation=ROOT/'results/source_generation'/phase['generation_id']
        g=read(generation/'generation.json')
        row={'task_key':task,'arm':phase.get('arm'),'status':phase['status'],
             'source_generation_reused':BATCH.name=='harness-improvement',
             'generation':{k:v for k,v in g.items() if k in ('id','status','stage','model_calls','error','candidate',
                 'parent_candidate','manifest_sha256','evaluation','evaluation_sha256','validation_pci','deliverable',
                 'plan','attempts','independent_validation','delivery_receipt')},
             'candidates':{},'measurements':[]}
        row['physical_optimization_requests']=len(list(work.glob('model-*-request.json')))
        row['saved_optimization_responses']=len(list(work.glob('model-*-response.json')))
        row['generation']['responses']=[{'path':str(path),'usage':read(path).get('usage',{})}
                                       for path in sorted(generation.rglob('response.json'))]
        write(Path(run_name)/'generation-prompt.json',read(generation/'prompt.json'))
        for key in ('independent_validation','delivery_receipt'):
            if g.get(key):write(Path(run_name)/(key.replace('_','-')+'.json'),read(g[key]['path']))
        for path in generation.rglob('normalized.json'):
            write(Path(run_name)/'generation-attempts'/path.relative_to(generation),read(path))
        for path in generation.rglob('proposal.diff'):
            dest=OUT/run_name/'generation-attempts'/path.relative_to(generation)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        for path in generation.rglob('process.log'):
            if 'compile' in path.relative_to(generation).parts:
                dest=OUT/run_name/'generation-attempts'/path.relative_to(generation)
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        for filename in ['experiment.json','model-ledger.json','frozen-guidance.json','messages.json','submissions.json','search-completed.json']:
            if (work/filename).exists():write(Path(run_name)/filename,read(work/filename))
        if (work/'decision.json').exists():row['decision']=read(work/'decision.json')
        records=read(work/'candidates.json') if (work/'candidates.json').exists() else {}
        for cid,record in records.items():
            candidate=CandidateStore().load(cid,task_key=task,task_hash=task_contract_hash(task))
            for filename,data in candidate.files.items():
                path=OUT/run_name/'sources'/cid/filename;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            write(Path(run_name)/'sources'/cid/'manifest.json',candidate.manifest)
            compile_log=work/('eval-'+cid[:12])/'compile/process.log'
            if compile_log.exists():
                destination=OUT/run_name/'compile'/cid/'process.log'
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(compile_log,destination)
            public={k:v for k,v in record.items() if k in ('plan','passed','cases','failure','comparison','graph_sha256','equivalent_device_graph','equivalent_to','change_feedback','timing_contract','execution_identity')}
            public['proposal']={k:v for k,v in record.get('proposal',{}).items() if k not in ('source','files','unified_diff')}
            public['failures']=checks(record.get('failures',[]))
            if record.get('report'):
                report=read(record['report'])
                public['checks']=checks(report.get('correctness',{}).get('cases',[]))
                public['tolerance_record']=report.get('tolerance_record')
                public['execution_backend']=report.get('execution_backend')
                public['launch_binding']=report.get('launch_binding')
                public['launch_backends']=sorted({r.get('launch_backend','unknown') for r in report.get('compile',{}).get('shapes',[])})
            if record.get('package'):
                public['launches']={shape:{'calls':item['graph']['calls'],'workspace':item['graph']['workspace']}
                                   for shape,item in read(record['package'])['cases'].items()}
            public['profiles']={sid:{k:v for k,v in profile['result'].items() if k in (
                'status','shape_id','shape','normal_benchmark','profiled_calls','kernel_calls',
                'kernel_timing','observed_launch_sequence','launch_configurations','hardware_counters',
                'limits','device_pci_bus_id')}
                for sid,profile in record.get('profiles',{}).items()}
            row['candidates'][cid]=public
        measurements=read(work/'measurements.json') if (work/'measurements.json').exists() else []
        for index,item in enumerate(measurements,1):
            report=read(item['report'])
            public={k:v for k,v in item.items() if k!='fresh_inputs'}
            public['fresh_input_hashes']={k:v.get('input_sha256') for k,v in item.get('fresh_inputs',{}).items()}
            public['checks']=checks(report.get('correctness',{}).get('cases',[]))
            public['device']=report.get('device');public['cost_seconds']=report.get('cost_seconds')
            raw=Path(item['report']).parent/'raw_timing.csv'
            if raw.exists():
                dest=OUT/run_name/'timing'/f'{index:03}-{item["label"]}.csv';dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(raw,dest);public['raw_timing']=str(dest.relative_to(OUT))
            row['measurements'].append(public)
        row['search_analysis']=search_analysis(work,records,row.get('decision',{}))
        summary['tasks'][run_name]=row
    production=Path('/srv/shaowenjie-storage/hlk')
    frozen=BATCH/'production-source-before.sha256'
    changes=[]
    for line in frozen.read_text().splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((production/name).read_bytes()).hexdigest()!=expected:changes.append(name)
    write(Path('production-integrity.json'),{'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'production_root':str(production),'checked_files':len(frozen.read_text().splitlines()),'changed_files':changes})
    shutil.copyfile(frozen,OUT/'production-source-before.sha256')
    for name in ['device-selection.json','cpu-regression.log','cpu-regression-study.log','smoke.log','smoke-passed.json','method-sha256.json']:
        if (BATCH/name).exists():shutil.copyfile(BATCH/name,OUT/name)
    if BATCH.name=='harness-improvement':
        if (BATCH/'pause-receipt.json').exists():write(Path('pause-receipt.json'),read(BATCH/'pause-receipt.json'))
        for relative,expected in read(BATCH/'method-sha256.json').items():
            source=(ROOT/relative).resolve()
            assert source.is_relative_to(ROOT) and hashlib.sha256(source.read_bytes()).hexdigest()==expected,'Frozen method changed'
            dest=OUT/'method'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
        if (BATCH/'export-validation.json').exists():shutil.copyfile(BATCH/'export-validation.json',OUT/'export-validation.json')
        for path in (BATCH/'diagnostics').rglob('report.json'):
            data=read(path)
            # Diagnostic inputs are public, but only export scalar checks and sampled times.
            records=data.get('records',[])
            for record in records.values() if isinstance(records,dict) else records:
                if 'checks' in record:
                    record['checks']={mode:{kind:{k:v for k,v in value.items() if k in ('status','reason','max_abs_error','bad_element_count','same_input_addresses','old_output_unchanged')}
                         for kind,value in pair.items()} for mode,pair in record['checks'].items()}
            write(Path('diagnostics')/path.relative_to(BATCH/'diagnostics'),data)
        for path in (BATCH/'diagnostics/softmax-regression').glob('*/binary-*-notes.txt'):
            dest=OUT/'diagnostics'/path.relative_to(BATCH/'diagnostics')
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        resources=BATCH/'diagnostics/softmax-regression/resource-summary.json'
        if resources.exists():write(Path('diagnostics/softmax-regression/resource-summary.json'),read(resources))
    write(Path('summary.json'),summary)
    # Fail before transfer if any evaluation-side final seed occurs in public bytes.
    private_values=[]
    for path in (BATCH/'optimization').glob('*/frozen-final-inputs.json'):
        private_values.extend(read(path)['seeds'])
    leaks=[]
    for path in OUT.rglob('*'):
        if not path.is_file():continue
        content=path.read_text(errors='replace')
        if any(re.search(r'(?<![\d.])'+re.escape(str(value))+r'(?![\d.])',content) for value in private_values):
            leaks.append(str(path.relative_to(OUT)))
    if leaks:raise RuntimeError('Private evaluation values found in public export files: '+str(leaks))
    manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest-sha256.json'}
    write(Path('manifest-sha256.json'),manifest)
    print(json.dumps({'export':str(OUT),'files':len(manifest),'production_changes':len(changes),'batch_status':state['status']}))


if __name__=='__main__':main()
