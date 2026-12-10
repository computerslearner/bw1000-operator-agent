"""New numeric validation under frozen weekly rules; no timing or model calls."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import torch

from . import calibrate_weekly as calibration
from .advanced_f32_reference import configure_cuda_precision
from .cuda import ROOT

REGISTRY = 'configs/tolerances_weekly_v2.json'
ARITY = {'OP01':2,'OP02':1,'OP03':1,'OP04':2,'OP05':3,'OP06':2,'OP07':3,'OP08':3}


def _path(owner, name):
    path = (owner/name).resolve()
    try: path.relative_to(owner.resolve())
    except ValueError: raise ValueError('Path escapes evidence owner: '+name) from None
    return path


def _sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def _pinned(owner, name, digest):
    path = _path(owner,name)
    if not path.is_file() or _sha(path)!=digest:
        raise ValueError('Pinned file missing or changed: '+name)
    return path


def load_binding(task, variant, root=ROOT):
    root = Path(root).resolve()
    if task not in ARITY: raise ValueError('Unknown weekly task')
    path = root/REGISTRY
    registry = json.loads(path.read_text(encoding='utf-8'))
    if (registry.get('schema_version')!=1 or registry.get('status')!='frozen'
            or registry.get('tolerance_status')!='frozen'
            or registry.get('joint_confirmation')!='confirmed'
            or registry.get('owner_confirmation',{}).get('status')!='confirmed'
            or registry.get('peer_confirmation',{}).get('status')!='confirmed'
            or not registry.get('frozen_version')):
        raise ValueError('Jointly frozen numeric registry required')
    entries = registry.get('tasks',[])
    if len(entries)!=8 or {e.get('task_id') for e in entries}!=set(ARITY):
        raise ValueError('Registry must contain exactly eight unique tasks')
    entry = next(e for e in entries if e['task_id']==task)
    if (entry.get('tolerance_status')!='frozen' or entry.get('joint_confirmation')!='confirmed'
            or entry.get('frozen_version')!=registry['frozen_version']):
        raise ValueError('Selected task has not been frozen')
    for item in (registry['spec_snapshot'],registry['calibration_summary']):
        _pinned(root,item['path'],item['sha256'])
    record_path = _pinned(root,entry['calibration_record'],entry['calibration_record_sha256'])
    record = json.loads(record_path.read_text(encoding='utf-8'))
    numeric_profile = 'F16-RND-v1' if task in ('OP07','OP08') else 'F32-v1'
    if (entry['numeric_profile']!=numeric_profile or record.get('numeric_profile')!=numeric_profile
            or record.get('task_id')!=task or record.get('status')!='measured_awaiting_joint_confirmation'):
        raise ValueError('Calibration task/profile/complete status mismatch')
    for key in ('atol','rtol'):
        value=entry.get(key)
        if (type(value) not in (int,float) or not math.isfinite(value) or value<0
                or value!=record['tolerance_record'][key]):
            raise ValueError('Frozen threshold differs from calibrated evidence: '+key)
    versions = ['add_relu'] if task=='OP01' else record['variants']
    if variant not in versions: raise ValueError('Candidate is not in the calibrated variant set')
    for name,digest in record['source_sha256'].items(): _pinned(root,name,digest)
    return {'root':root,'owner':record_path.parent,'task':task,'variant':variant,
            'atol':entry['atol'],'rtol':entry['rtol'],'numeric_profile':numeric_profile,
            'registry_file':REGISTRY,'registry_sha256':_sha(path),
            'frozen_version':registry['frozen_version'],'record':record,
            'calibration_record':entry['calibration_record'],
            'calibration_record_sha256':entry['calibration_record_sha256']}


def archived_inputs(binding):
    seen=set();task=binding['task']
    for case in binding['record']['cases']:
        cid=case['case_id']
        if cid in seen: raise ValueError('Duplicate input case')
        seen.add(cid)
        path=_pinned(binding['owner'],case['artifact'],case['artifact_sha256'])
        payload=torch.load(path,map_location='cpu',weights_only=True)
        args=(payload['a'],payload['b']) if task=='OP01' else tuple(payload['inputs'])
        dtype=torch.float16 if binding['numeric_profile']=='F16-RND-v1' else torch.float32
        if len(args)!=ARITY[task] or any(not isinstance(x,torch.Tensor) or x.dtype!=dtype
                or x.device.type!='cpu' or not x.is_contiguous() or x.numel()==0
                or not torch.isfinite(x).all().item() for x in args):
            raise ValueError('Archived inputs violate the frozen interface')
        yield case,args
    if not seen: raise ValueError('Empty frozen case set')


def accepted(result):
    # This translation is used only on a NEW comparison after load_binding.
    # Original calibration observations remain unchanged.
    return dict(result,status='pass') if result['status']=='provisional_pass' else dict(result)


def _reference(task):
    return (lambda a,b:torch.relu(a+b)) if task=='OP01' else calibration.reference(task)


def _candidate(task,variant):
    if task=='OP01':
        from .cuda import load_cuda
        module=load_cuda('exercises')
        return lambda a,b:module.add_relu(a,b,256)
    return calibration.functions(task)[variant]


def _stages(binding,case,args,tol):
    task=binding['task']
    if task not in ('OP07','OP08'):return [],None
    from .advanced_f32_cuda import load_advanced_f32_cuda
    from . import advanced_f32_reference as refs
    module=load_advanced_f32_cuda('exercises');name=calibration.TASKS[task]
    fresh=tuple(t.clone() for t in args);before=tuple(t.clone() for t in fresh)
    actual=getattr(module,name+'_stages')(*fresh,256)
    expected=getattr(refs,'ref_'+name+'_stages')(*(t.clone() for t in args))
    torch.cuda.synchronize()
    inputs_unchanged=all(calibration._equal(a,b) for a,b in zip(fresh,before))
    records=[]
    for stage,y,ref in zip(('C','D','Y') if task=='OP07' else ('U','Y'),actual,expected):
        limits=(0.,0.) if case['case_id'].startswith('H') and stage!='Y' else tol
        r=accepted(calibration.measure(y,ref,limits));r.update(stage=stage,atol=limits[0],rtol=limits[1])
        if not inputs_unchanged:r.update(status='interface_fail',reason='stage call modified input bytes')
        records.append(r)
    return records,{'candidate_stages':tuple(t.cpu() for t in actual),
                    'reference_stages':tuple(t.cpu() for t in expected)}


@torch.inference_mode()
@torch.autocast(device_type='cuda',enabled=False)
def evaluate(task,variant,output,root=ROOT):
    output=Path(output)
    if output.exists() or output.parent.exists():
        raise FileExistsError('Use a new observation directory; refusing overwrite')
    binding=load_binding(task,variant,root)
    inputs=list(archived_inputs(binding)) # All hashes checked before CUDA compilation.
    if not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError('This frozen registry requires NVIDIA CUDA')
    environment=binding['record']['environment']
    if (str(torch.__version__)!=environment['torch'] or torch.version.cuda!=environment['cuda']
            or torch.cuda.get_device_name()!=environment['device']):
        raise RuntimeError('Runtime differs from the calibrated CUDA environment')
    precision=configure_cuda_precision();fn=_candidate(task,variant);ref=_reference(task)
    tol=(binding['atol'],binding['rtol']);records=[]
    output.parent.mkdir(parents=True)
    for case,cpu_args in inputs:
        args=tuple(t.to('cuda') for t in cpu_args)
        result,actual,expected=calibration.validate_call(fn,ref,args,tol)
        result=accepted(result)
        stages,stage_payload=_stages(binding,case,args,tol)
        path=output.parent/'cases'/(case['case_id']+'.pt');path.parent.mkdir(exist_ok=True)
        torch.save({'candidate':actual.cpu() if isinstance(actual,torch.Tensor) else None,
                    'reference':expected.cpu(),**(stage_payload or {})},path)
        records.append({'case_id':case['case_id'],'input_artifact':str((binding['owner']/case['artifact']).relative_to(binding['root'])).replace('\\','/'),
            'input_artifact_sha256':case['artifact_sha256'],'stored_reference_used':False,
            **result,'stages':stages,'artifact':path.relative_to(output.parent).as_posix(),'artifact_sha256':_sha(path)})
    life_raw={};life=accepted(calibration.lifecycle(fn,ref,inputs[0][1],tol,'cuda',life_raw))
    torch.save(life_raw,output.parent/'lifecycle.pt')
    life.update(artifact='lifecycle.pt',artifact_sha256=_sha(output.parent/'lifecycle.pt'))
    good=all(c['status']=='pass' and all(s['status']=='pass' for s in c['stages']) for c in records)
    good=good and life['status']=='pass'
    report={'schema_version':1,'spec_version':'weekly-v2.0',
        'run_id':datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'),
        'task_id':task,'variant':variant,'block':256,'numeric_profile':binding['numeric_profile'],
        'status':'pass' if good else 'fail','correct':good,'tolerance_status':'frozen',
        'frozen_version':binding['frozen_version'],'atol':tol[0],'rtol':tol[1],
        'registry_file':binding['registry_file'],'registry_sha256':binding['registry_sha256'],
        'calibration_record':binding['calibration_record'],
        'calibration_record_sha256':binding['calibration_record_sha256'],
        'calibrated_sources_sha256':binding['record']['source_sha256'],
        'evaluator_source_sha256':{name:_sha(binding['root']/name) for name in (
            'operator_bench/frozen_evaluate.py','operator_bench/calibrate_weekly.py')},
        'cases':records,'lifecycle':life,'precision_settings':precision,
        'environment':{'torch':str(torch.__version__),'cuda':torch.version.cuda,
                       'device':torch.cuda.get_device_name(),
                       'device_uuid':str(torch.cuda.get_device_properties(0).uuid)},
        'evidence_class':'new frozen numeric validation',
        'timing_status':'not_run','formal_performance':False,'model_requests':0}
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=ARITY,required=True)
    parser.add_argument('--variant',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    try:report=evaluate(args.task,args.variant,args.output)
    except FileExistsError as error:parser.error(str(error))
    except Exception as error:
        parser.exit(1,type(error).__name__+': '+str(error)+'\n')
    print(json.dumps({key:report[key] for key in ('task_id','variant','status','tolerance_status','timing_status')}))
    raise SystemExit(0 if report['correct'] else 1)


if __name__=='__main__':main()
