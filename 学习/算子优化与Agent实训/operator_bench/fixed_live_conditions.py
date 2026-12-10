"""Validate the common fixed/live protocol without measuring kernels or calling a model."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import torch

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'configs/fixed_live_v2.json'


def common_rules():
    return dict(spec_version='weekly-v2.0',numeric_profile='F32-v1',decision_budget=2,
                tolerance_status='provisional',rounds=3,warmup=20,event_samples=50,
                wall_groups=5,wall_repeats=50,scheduling_seed=17,timing_seed=2026,
                primary_metric='wall_group_mean_us',aggregation='pooled samples median, Event/wall separate',
                group_repeats=1,group_order={'OP02':['fixed','live'],'OP06':['live','fixed']},
                fixed_policy='ascending untested parameter',baseline_policy='same implementation and inputs; remeasure separately in each group',
                cache_policy='compile/load all legal modules before each group; normal warm execution; no cache purge',
                extra_remeasurements=0,profile_feedback=False,graph_capture=False,
                feedback='contract, shared structural facts, own baseline and own new tool results only',
                attempt_policy='invalid, duplicate, compile, correctness and network failures consume a decision slot; no automatic retry',
                selection='highest observed valid score; retain incumbent on ties; no reliable-gain claim',
                cost_policy='baseline and preparation excluded from new-candidate count but included in cost',
                formal_performance_claims=False)


def model_rules():
    return dict(provider='openai_compatible',url='http://62.234.219.72:8003/v1/chat/completions',
                model='Qwen3.8-Flash-Next',auth_required=False,max_tokens=1024,temperature=0.7,
                chat_template_kwargs={'enable_thinking':False})


def adapters():
    from . import matmul_f32_agent, reduce_f32_agent
    return {'OP02':reduce_f32_agent,'OP06':matmul_f32_agent}


def _sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_model(c):
    path=Path(os.environ.get('OPLAB_MODEL_CONFIG',ROOT/'configs/model.json'))
    raw=json.loads(path.read_text(encoding='utf-8'))
    actual={key:raw.get(key) for key in model_rules()}
    for env,key in [('OPLAB_MODEL_PROVIDER','provider'),('OPLAB_MODEL_URL','url'),('OPLAB_MODEL','model')]:
        if env in os.environ:actual[key]=os.environ[env]
    if actual!=c['model']:raise ValueError('effective model configuration differs from common conditions')
    return actual  # Only the explicit public fields; no headers or API keys.


def input_manifest(task_id):
    if task_id=='OP02':
        from .reduce_split_f32 import cases
        return [(cid,(x,),'reduce-split-inputs') for cid,_,x in cases()]
    from .advanced_f32_check import _matmul_cases
    return [(cid,args,'matmul-f32-inputs') for cid,_,args in _matmul_cases()]


def verify_inputs(c,task_id):
    rows=c['tasks'][task_id]['inputs']
    expected=input_manifest(task_id)
    if [r['case_id'] for r in rows]!=[x[0] for x in expected]:raise ValueError('input case set/order differs')
    for row,(case_id,original,folder) in zip(rows,expected):
        name=f'results/learning/11_v2_f32/{folder}/{case_id}.pt'
        if row['file']!=name:raise ValueError('input path differs')
        p=ROOT/name
        if _sha(p)!=row['file_sha256']:raise ValueError('input file hash differs: '+case_id)
        saved=torch.load(p,map_location='cpu',weights_only=True)
        saved=(saved,) if isinstance(saved,torch.Tensor) else tuple(saved)
        if len(saved)!=len(original):raise ValueError('input arity differs')
        for x,y in zip(saved,original):
            if (not isinstance(x,torch.Tensor) or x.dtype!=torch.float32 or x.shape!=y.shape or not x.is_contiguous()
                    or not torch.equal(x.view(torch.uint8),y.view(torch.uint8))):raise ValueError('input content differs: '+case_id)
        content=hashlib.sha256(b''.join(x.numpy().tobytes() for x in saved)).hexdigest()
        if content!=row['input_sha256']:raise ValueError('input content hash differs: '+case_id)


def load_conditions(path=None):
    p=Path(path) if path else DEFAULT
    c=json.loads(p.read_text(encoding='utf-8'))
    if c.get('common')!=common_rules() or c.get('model')!=model_rules():raise ValueError('common/model rules differ')
    if c.get('condition_id')!='weekly-v2.0-f32-fixed-live-202' or c.get('status')!='prepared_provisional':
        raise ValueError('condition identity/status differs')
    if set(c.get('tasks',{}))!={'OP02','OP06'}:raise ValueError('both tasks required')
    required_sources={'operator_bench/fixed_live_conditions.py','tests/test_fixed_live_conditions.py'}
    for task_id,module in adapters().items():
        task=c['tasks'][task_id]
        actual=json.loads(json.dumps(module.contract()))
        order=[2,4] if task_id=='OP02' else [32]
        if task['contract']!=actual or task['candidate_order']!=order:raise ValueError('task space/contract differs: '+task_id)
        required_sources.update(module.SOURCE_FILES)
        verify_inputs(c,task_id)
    if set(c.get('source_sha256',{}))!=required_sources:raise ValueError('source lock coverage differs')
    for name,digest in c['source_sha256'].items():
        if _sha(ROOT/name)!=digest:raise ValueError('source changed: '+name)
    validate_model(c)
    return c


def validate_measurement(c,task_id,measured):
    task=c['tasks'][task_id]
    hashes={r['case_id']:r['input_sha256'] for r in task['inputs']}
    if set(measured.get('shapes',{}))!=set(task['contract']['shapes']):raise ValueError('measurement shape coverage differs')
    for sid,r in measured['shapes'].items():
        # Failed tool results remain failures; do not turn a missing value into a success.
        if r.get('correct',True) and r.get('input_sha256')!=hashes[sid+'-random-2026']:
            raise ValueError('measurement input differs: '+sid)


def validate_response(c,record):
    body=record.get('request',{})
    expected=c['model']
    if (record.get('provider')!=expected['provider'] or record.get('url')!=expected['url']
            or record.get('model')!=expected['model'] or record.get('reported_model')!=expected['model']
            or any(body.get(k)!=expected[k] for k in ('max_tokens','temperature','chat_template_kwargs'))):
        error=ValueError('actual model response/request differs from common conditions')
        error.model_record=record
        raise error


def check_runtime(c):
    if not torch.cuda.is_available() or torch.version.hip:raise ValueError('NVIDIA CUDA runtime required')
    prop=torch.cuda.get_device_properties(0)
    uuid=str(prop.uuid).removeprefix('GPU-')
    target=c['runtime']
    if (uuid!=target['device_uuid'].removeprefix('GPU-') or prop.name!=target['device']
            or torch.__version__!=target['torch'] or torch.version.cuda!=target['cuda']):
        raise ValueError('runtime device/PyTorch/CUDA differs')
    device=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,driver_version','--format=csv,noheader'],text=True,timeout=15)
    matched=[line for line in device.splitlines() if line.split(',')[0].strip()==target['device_uuid']]
    if len(matched)!=1 or matched[0].split(',')[1].strip()!=target['driver']:raise ValueError('driver differs')
    nvcc=subprocess.check_output([target['nvcc'],'--version'],text=True,timeout=15)
    if target['nvcc_version'] not in nvcc:raise ValueError('compiler differs')
    return dict(device=prop.name,device_uuid=target['device_uuid'],torch=torch.__version__,cuda=torch.version.cuda,
                driver=target['driver'],nvcc_version=target['nvcc_version'])


def prepare_runtime(c,task_id):
    runtime=check_runtime(c)
    validate_model(c)
    started=time.perf_counter()
    if task_id=='OP02':
        from .reduce_split_f32 import load_cuda,load_split
        modules=[load_cuda(),load_split()]
    else:
        from .advanced_f32_cuda import load_advanced_f32_cuda
        modules=[load_advanced_f32_cuda()]
    torch.cuda.synchronize()
    return dict(runtime=runtime,cache_policy=c['common']['cache_policy'],
                loaded_modules=[m.__file__ for m in modules],compile_or_load_seconds=time.perf_counter()-started)


def binding(path,task_id,budget):
    path=Path(path).resolve()
    c=load_conditions(path)
    if budget!=c['common']['decision_budget']:raise ValueError('comparison declares two decision slots for both groups')
    relative=path.relative_to(ROOT).as_posix()
    metadata=dict(condition_id=c['condition_id'],sha256=_sha(path),file=relative,task_id=task_id,
                  shared_priors=c['tasks'][task_id]['shared_priors'],formal_ready=False)
    return c,metadata,relative


def audit(c,runtime=False):
    return dict(status='conditions_ready_provisional',formal_ready=False,model_requested=False,benchmark_executed=False,
                condition_id=c['condition_id'],tasks=list(c['tasks']),input_cases=sum(len(t['inputs']) for t in c['tasks'].values()),
                source_files=len(c['source_sha256']),group_order=c['common']['group_order'],
                runtime=check_runtime(c) if runtime else None,
                pending=['tolerance calibration and joint registration','fixed/live execution under these conditions'],
                recorded_at=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default=str(DEFAULT))
    p.add_argument('--runtime',action='store_true')
    p.add_argument('--output')
    a=p.parse_args()
    if a.output and Path(a.output).exists():p.error('output exists; use a new audit path')
    c=load_conditions(a.config)
    r=audit(c,a.runtime)
    r['conditions_sha256']=_sha(Path(a.config))
    if a.output:
        out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x',encoding='utf-8') as f:json.dump(r,f,ensure_ascii=False,indent=2)
    print(json.dumps(r,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
