"""One fixed/live group using frozen numeric gates and weekly timing; bounded parameters only."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .frozen_benchmark import ROOT,PROTOCOL,load_protocol,benchmark,sha
from .frozen_evaluate import load_binding
from .budget_agent import BudgetTask,run_budget,observed_score
from .agent import request_decision
from . import fixed_live_conditions as shared


def space(task):
    if task=='OP02':return 'splits',1,{1:'split1',2:'split2',4:'split4'}
    if task=='OP06':return 'bk',16,{16:'matmul_f32_row_bk16',32:'matmul_f32_row_bk32'}
    raise ValueError('Only OP02 and OP06 belong to this comparison')


def confirmation_choice(baseline,best,ratio):
    if best==baseline:return {'selected':baseline,'status':'incumbent_retained'}
    supported=type(ratio) in (int,float) and math.isfinite(ratio) and ratio>1
    return {'selected':best if supported else baseline,
            'status':'observed_order_supported' if supported else 'gain_unconfirmed_retain_baseline'}


def contract(task,p):
    from . import reduce_f32_agent,matmul_f32_agent
    old=(reduce_f32_agent if task=='OP02' else matmul_f32_agent).contract()
    _,base,variants=space(task);binding=load_binding(task,variants[base])
    old.update(tolerance_status='frozen',correctness_cases=len(binding['record']['cases']),
               numeric_frozen_version=binding['frozen_version'],measurement_protocol=p['protocol_id'],
               evidence_class='weekly frozen-protocol observations; no statistical superiority claim')
    return old


def choose(task,history,p,c):
    from .reduce_f32_agent import validate_splits
    from .matmul_f32_agent import validate_bk
    parameter,_,variants=space(task);validate=validate_splits if task=='OP02' else validate_bk
    shared.validate_model({'model':p['model']})
    schema={'type':'object','properties':{parameter:{'type':'integer','enum':list(variants)},
             'reason':{'type':'string','minLength':1,'maxLength':1000}},
            'required':[parameter,'reason'],'additionalProperties':False}
    feedback=[{k:r[k] for k in (parameter,'correct','score','status','reason','error','shapes') if k in r} for r in history]
    prompt={'contract':c,'history':feedback,'shared_priors':p['shared_priors'][task],
            'remaining_values':[v for v in variants if v not in {r.get(parameter) for r in history}]}
    instruction=('Choose one untested remaining value from the registered templates. Read only this group actual '
                 'baseline and feedback; minimize geometric mean full-call wall time on the contract score shapes. '
                 'Return JSON parameter and reason only. Never emit code or commands, invent measurements, or '
                 'change numeric rules. The tool retains the incumbent if every candidate is slower.')
    decision,record=request_decision(prompt,instruction,schema,validate)
    shared.validate_response({'model':p['model']},record)
    return decision,record


def numeric(task,variant,directory):
    output=directory/'report.json'
    command=[sys.executable,'-B','-m','operator_bench.frozen_evaluate','--task',task,
             '--variant',variant,'--output',str(output)]
    process=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
    directory.parent.mkdir(parents=True,exist_ok=True)
    directory.with_suffix('.log').write_text(process.stdout,encoding='utf-8')
    if process.returncode!=0:raise ValueError('Frozen numeric gate failed: '+process.stdout[-2000:])
    return output


def run(task,mode,output):
    output=Path(output).resolve()
    if output.exists() or output.parent.exists():raise FileExistsError('Use a new group directory')
    started=time.perf_counter();p,protocol_sha=load_protocol();parameter,baseline,variants=space(task)
    c=contract(task,p);output.parent.mkdir(parents=True)
    from .reduce_f32_agent import validate_splits
    from .matmul_f32_agent import validate_bk
    validate=validate_splits if task=='OP02' else validate_bk
    def evaluate(value,directory):
        t=time.perf_counter();directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
        try:
            gate=numeric(task,variants[value],directory/'numeric')
            measured=benchmark(task,variants[value],gate,directory/'timing/report.json')
            return {parameter:value,'correct':True,'status':'pass','shapes':measured['shapes'],
                    'numeric_report':str(gate),'timing_report':str(directory/'timing/report.json'),
                    'elapsed_seconds':time.perf_counter()-t}
        except Exception as error:
            return {parameter:value,'correct':False,'status':'invalid_candidate','error':str(error),
                    'shapes':{},'elapsed_seconds':time.perf_counter()-t}
    def prepare():
        from .frozen_evaluate import _candidate
        t=time.perf_counter();runtime=shared.check_runtime({'runtime':p['runtime']})
        shared.validate_model({'model':p['model']})
        for variant in variants.values():_candidate(task,variant)
        return {'runtime':runtime,'cache_policy':p['cache_policy'],
                'loaded_variants':list(variants.values()),'compile_or_load_seconds':time.perf_counter()-t}
    definition=BudgetTask(parameter,tuple(variants),baseline,lambda:c,evaluate,
        lambda h:choose(task,h,p,c),validate,
        lambda a,b:observed_score(a,b,c['shapes'],c['score_shapes']),
        tuple(list(p['source_sha256'])+[PROTOCOL,'configs/tolerances_weekly_v2.json']),prepare)
    trace_path=output.parent/'budget-trace.json'
    raw=run_budget(definition,mode,2,trace_path,common_conditions={
        'condition_id':p['protocol_id'],'sha256':protocol_sha,'task_id':task,
        'numeric_registry_sha256':p['registry_sha256'],'weekly_protocol_ready':True})
    best=raw['best_valid'][parameter] if raw.get('best_valid') else baseline
    confirmation={'status':'not_run'};selected=confirmation_choice(baseline,baseline,None)
    confirmation_started=time.perf_counter()
    if raw['status']=='development_complete' and best!=baseline:
        try:
            directory=output.parent/'confirmation'
            base_gate=numeric(task,variants[baseline],directory/'baseline-numeric')
            best_gate=numeric(task,variants[best],directory/'candidate-numeric')
            confirmed=benchmark(task,variants[best],best_gate,directory/'timing/report.json',variants[baseline],base_gate)
            ratios=[confirmed['shapes'][s]['wall_speedup'] for s in c['score_shapes']]
            ratio=math.exp(sum(math.log(x) for x in ratios)/len(ratios))
            selected=confirmation_choice(baseline,best,ratio)
            confirmation={'status':selected['status'],'score':ratio,'report':str(directory/'timing/report.json'),
                          'shape_ratios':{s:r['wall_speedup'] for s,r in confirmed['shapes'].items()}}
        except Exception as error:
            selected=confirmation_choice(baseline,best,None)
            confirmation={'status':'confirmation_failed_retain_baseline','error':str(error)}
    elif best==baseline:confirmation={'status':'not_applicable_incumbent_retained'}
    if load_protocol()[1]!=protocol_sha:raise ValueError('Protocol changed during group')
    result={'status':'complete' if raw['status']=='development_complete' else 'error',
        'task_id':task,'mode':mode,'protocol_id':p['protocol_id'],'protocol_sha256':protocol_sha,
        'tolerance_status':'frozen','budget':2,'budget_used':raw['budget_used'],'stop_reason':raw.get('stop_reason'),
        'best_observed':raw.get('best_valid'),'selection_after_confirmation':{parameter:selected['selected'],'status':selected['status']},
        'confirmation':confirmation,'confirmation_seconds':time.perf_counter()-confirmation_started,
        'budget_trace':trace_path.name,'budget_trace_sha256':sha(trace_path),
        'weekly_protocol_conformant':True,'graduation_formal_evidence':False,
        'raw_engine_status':raw['status'],'reliable_gain_claim':False,
        'costs':raw['costs'],'elapsed_seconds':time.perf_counter()-started,
        'elapsed_scope':'entry through budget execution and independent confirmation; final serialization/archive excluded'}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',choices=['OP02','OP06'],required=True)
    p.add_argument('--mode',choices=['fixed','live'],required=True);p.add_argument('--output',required=True);a=p.parse_args()
    import fcntl
    lock=ROOT/'temp/matmul-benchmark.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);r=run(a.task,a.mode,a.output)
    print(json.dumps({k:r[k] for k in ('status','task_id','mode','budget_used','selection_after_confirmation')}))
    raise SystemExit(0 if r['status']=='complete' else 1)


if __name__=='__main__':main()
