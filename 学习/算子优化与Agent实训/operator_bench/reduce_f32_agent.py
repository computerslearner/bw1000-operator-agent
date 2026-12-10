"""OP02 development Agent: choose one registered split factor, then use real tools."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from .agent import request_decision
from .budget_agent import BudgetTask, observed_score, run_budget
from .reduce_split_f32 import ROOT, SHAPES, SOURCES, SPLITS, source_hashes

SOURCE_FILES = [*SOURCES, 'operator_bench/agent.py', 'operator_bench/budget_agent.py',
                'operator_bench/reduce_f32_agent.py', 'tests/test_reduce_f32_agent.py']


def contract():
    return dict(task_id='OP02', spec_version='weekly-v2.0', numeric_profile='F32-v1',
                input_dtype='float32', accumulation_dtype='float32', output_dtype='float32',
                block=256, allowed_splits=list(SPLITS), baseline_splits=1,
                output_shape='[M,1]', reference='torch.sum(X, -1, keepdim=True, dtype=torch.float32)',
                shapes={f'R{i+1:02d}': list(s) for i,s in enumerate(SHAPES)},
                score_shapes=['R05','R06'], score_metric='wall baseline/candidate geometric mean',
                seeds=[2026,2027], timing_seed=2026, rounds=3, correctness_cases=19,
                atol=1e-3, rtol=1e-5, tolerance_status='provisional',
                implementation='splits1 is the unchanged one-block-per-row baseline; splits2/4 use partial and merge kernels',
                timing_scope='full call including output allocation, FP32 workspace allocation and both kernels when split',
                shared_prior='Templates already had development measurements; this integration run is not a blinded experiment.',
                evidence_class='development integration; formal protocol and reliable-gain rule pending')


def validate_splits(value):
    if (not isinstance(value,dict) or set(value)!={'splits','reason'}
            or type(value['splits']) is not int or value['splits'] not in SPLITS
            or not isinstance(value['reason'],str) or not value['reason'].strip() or len(value['reason'])>1000):
        raise ValueError('return only splits=1/2/4 and a nonempty reason of at most 1000 characters')
    return dict(value)


def choose_splits(history, *, shared_conditions=None):
    schema=dict(type='object', properties=dict(splits=dict(type='integer',enum=list(SPLITS)),
                reason=dict(type='string',minLength=1,maxLength=1000)),
                required=['splits','reason'],additionalProperties=False)
    feedback=[{k:r[k] for k in ('splits','correct','score','status','reason','error','shapes') if k in r} for r in history]
    prompt=dict(contract=contract(),history=feedback,
                remaining_splits=[s for s in SPLITS if s not in {r.get('splits') for r in history}])
    if shared_conditions is not None:
        prompt['shared_priors']=shared_conditions['tasks']['OP02']['shared_priors']
    instruction=('Choose an untested remaining_splits for the registered FP32 ReduceSum templates. '
                 'Read the actual baseline and previous tool results; minimize geometric mean full-call wall latency '
                 'on R05/R06 while passing all eight shapes and special cases. Block remains 256. '
                 'More blocks may cost workspace and a second launch; never assume higher parallelism is faster. '
                 'Return JSON with splits and a short reason. Do not invent measurements or emit code/commands. '
                 'This is candidate exploration; the program retains the baseline if all candidates are slower.')
    return request_decision(prompt,instruction,schema,validate_splits)


def score(baseline,candidate):
    c=contract()
    return observed_score(baseline,candidate,c['shapes'],c['score_shapes'])


def evaluate_splits(splits,directory):
    if type(splits) is not int or splits not in SPLITS:
        raise ValueError('unregistered split factor')
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    expected_sources=source_hashes()
    shapes,jobs={},[]
    for index,shape in enumerate(SHAPES):
        sid=f'R{index+1:02d}'
        output=directory/(sid.lower()+'.json')
        command=[sys.executable,'-B','-m','operator_bench.reduce_split_f32','--mode','benchmark',
                 '--splits',str(splits),'--shape-id',str(index),
                 '--inputs-dir',str(directory.parent/'inputs'),'--output',str(output)]
        job_start=time.perf_counter()
        entry=dict(status='error',correct=False,file=str(output))
        job=dict(shape_id=sid,command=command)
        try:
            proc=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=300)
            output.with_suffix('.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
            job['returncode']=proc.returncode
            d=json.loads(output.read_text(encoding='utf-8')) if output.exists() else {}
            validation=d.get('validation',{})
            if (proc.returncode!=0 or d.get('correct') is not True or validation.get('correct') is not True
                    or d.get('numeric_profile')!='F32-v1' or d.get('task_id')!='OP02'
                    or d.get('block')!=256 or d.get('splits')!=splits or d.get('shape')!=list(shape)
                    or d.get('shape_id')!=sid or d.get('source_sha256')!=expected_sources
                    or len(d.get('rounds',[]))!=3 or validation.get('cases')!=19
                    or len(validation.get('case_results',[]))!=19
                    or validation.get('atol')!=1e-3 or validation.get('rtol')!=1e-5
                    or any(c.get('over_threshold_count')!=0 for c in validation.get('case_results',[]))):
                raise ValueError('tool failed or returned incompatible validation/metadata')
            timing=d['timing']['candidate']
            entry.update(status='provisional_pass',correct=True,
                         wall_us=timing['wall_group_mean_us'],event_us=timing['event_single_us'],input_sha256=d['input_sha256'],
                         compile_or_load_seconds=d['compile_or_load_seconds'])
        except (OSError,ValueError,KeyError,subprocess.TimeoutExpired) as error:
            entry['error']=str(error)
            if isinstance(error,subprocess.TimeoutExpired):
                job['timeout_seconds']=300
                parts=[p.decode('utf-8',errors='replace') if isinstance(p,bytes) else p or ''
                       for p in (error.stdout,error.stderr)]
                output.with_suffix('.log').write_text(''.join(parts)+'\n'+str(error),encoding='utf-8')
        job['elapsed_seconds']=time.perf_counter()-job_start
        shapes[sid]=entry
        jobs.append(job)
    return dict(splits=splits,correct=all(s['correct'] for s in shapes.values()),shapes=shapes,
                jobs=jobs,elapsed_seconds=time.perf_counter()-started)


def run(mode,budget,output,conditions=None):
    metadata=None
    evaluate,choose,prepare=evaluate_splits,choose_splits,None
    sources=list(SOURCE_FILES)
    if conditions is not None:
        from . import fixed_live_conditions as shared
        c,metadata,path=shared.binding(conditions,'OP02',budget)
        def evaluate(value,directory):
            r=evaluate_splits(value,directory)
            shared.validate_measurement(c,'OP02',r)
            return r
        def choose(history):
            shared.validate_model(c)
            decision,record=choose_splits(history,shared_conditions=c)
            shared.validate_response(c,record)
            return decision,record
        prepare=lambda:shared.prepare_runtime(c,'OP02')
        sources+=['operator_bench/fixed_live_conditions.py','tests/test_fixed_live_conditions.py',path]
    task=BudgetTask('splits',tuple(SPLITS),1,contract,evaluate,choose,
                    validate_splits,score,tuple(sources),prepare=prepare)
    return run_budget(task,mode,budget,output,common_conditions=metadata)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['contract','fixed','live'],default='contract')
    p.add_argument('--budget',type=int,choices=[1,2],default=2)
    p.add_argument('--output')
    p.add_argument('--conditions',help='common comparison configuration; declared budget must match')
    a=p.parse_args()
    if a.mode=='contract':
        print(json.dumps(contract(),ensure_ascii=False,indent=2))
        return
    if not a.output:p.error('fixed/live requires a new --output')
    import fcntl
    lock=ROOT/'temp/matmul-benchmark.lock'  # Same measurement lock as the existing MatMul adapter.
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=run(a.mode,a.budget,a.output,a.conditions)
    print(json.dumps({k:r[k] for k in ('status','budget_used','best_valid')},ensure_ascii=False))
    raise SystemExit(0 if r['status']=='development_complete' else 1)


if __name__=='__main__':main()
