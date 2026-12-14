"""Export public three-scale results; leave evaluation inputs and final seeds remote."""
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from optimization.candidates import CandidateStore,task_contract_hash
from runner.contract import ROOT

BATCH=ROOT/'learning/three-scales'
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


def main():
    state=read(BATCH/'batch-state.json')
    assert state['status'] in ('completed','completed_with_missing'),'The batch has not reached a terminal state'
    OUT.mkdir(exist_ok=True)
    summary={'protocol':read(BATCH/'protocol.json'),'batch':state,'tasks':{}}
    for task,phase in state['tasks'].items():
        work=BATCH/'optimization'/task
        generation=ROOT/'results/source_generation'/phase['generation_id']
        g=read(generation/'generation.json')
        row={'generation':{k:v for k,v in g.items() if k in ('id','status','stage','model_calls','error','candidate',
                 'parent_candidate','manifest_sha256','evaluation','evaluation_sha256','validation_pci','deliverable',
                 'plan','attempts','independent_validation','delivery_receipt')},
             'candidates':{},'measurements':[]}
        row['physical_optimization_requests']=len(list(work.glob('model-*-request.json')))
        row['saved_optimization_responses']=len(list(work.glob('model-*-response.json')))
        row['generation']['responses']=[{'path':str(path),'usage':read(path).get('usage',{})}
                                       for path in sorted(generation.rglob('response.json'))]
        write(Path(task)/'generation-prompt.json',read(generation/'prompt.json'))
        for key in ('independent_validation','delivery_receipt'):
            if g.get(key):write(Path(task)/(key.replace('_','-')+'.json'),read(g[key]['path']))
        for path in generation.rglob('normalized.json'):
            write(Path(task)/'generation-attempts'/path.relative_to(generation),read(path))
        for path in generation.rglob('proposal.diff'):
            dest=OUT/task/'generation-attempts'/path.relative_to(generation)
            dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        for path in generation.rglob('process.log'):
            if 'compile' in path.relative_to(generation).parts:
                dest=OUT/task/'generation-attempts'/path.relative_to(generation)
                dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        for name in ['experiment.json','model-ledger.json','frozen-guidance.json','messages.json']:
            if (work/name).exists():write(Path(task)/name,read(work/name))
        if (work/'decision.json').exists():row['decision']=read(work/'decision.json')
        records=read(work/'candidates.json') if (work/'candidates.json').exists() else {}
        for cid,record in records.items():
            candidate=CandidateStore().load(cid,task_key=task,task_hash=task_contract_hash(task))
            for name,data in candidate.files.items():
                path=OUT/task/'sources'/cid/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
            write(Path(task)/'sources'/cid/'manifest.json',candidate.manifest)
            compile_log=work/('eval-'+cid[:12])/'compile/process.log'
            if compile_log.exists():
                destination=OUT/task/'compile'/cid/'process.log'
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(compile_log,destination)
            public={k:v for k,v in record.items() if k in ('plan','passed','cases','failure','comparison','graph_sha256','equivalent_device_graph')}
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
                dest=OUT/task/'timing'/f'{index:03}-{item["label"]}.csv';dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(raw,dest);public['raw_timing']=str(dest.relative_to(OUT))
            row['measurements'].append(public)
        summary['tasks'][task]=row
    production=Path('/srv/shaowenjie-storage/hlk')
    frozen=BATCH/'production-source-before.sha256'
    changes=[]
    for line in frozen.read_text().splitlines():
        expected,name=line.split('  ',1)
        if hashlib.sha256((production/name).read_bytes()).hexdigest()!=expected:changes.append(name)
    write(Path('production-integrity.json'),{'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'production_root':str(production),'checked_files':len(frozen.read_text().splitlines()),'changed_files':changes})
    shutil.copyfile(frozen,OUT/'production-source-before.sha256')
    for name in ['device-selection.json','cpu-regression.log','smoke.log','smoke-passed.json']:
        if (BATCH/name).exists():shutil.copyfile(BATCH/name,OUT/name)
    write(Path('summary.json'),summary)
    manifest={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest-sha256.json'}
    write(Path('manifest-sha256.json'),manifest)
    print(json.dumps({'export':str(OUT),'files':len(manifest),'production_changes':len(changes),'batch_status':state['status']}))


if __name__=='__main__':main()
