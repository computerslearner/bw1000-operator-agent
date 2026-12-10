"""Offline M2 recomputation from anonymous medians; standard library only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

BASIC=('add_relu_fp16_v1','reduce_sum_v1','softmax_v1','rmsnorm_v1','matmul_v1')


def flag(text):return str(text).lower()=='true'


def recompute(directory):
    root=Path(directory);receipt=json.loads((root/'anonymous-evaluation-receipt.json').read_bytes())
    data=root/'opaque-evaluation-cases.csv'
    if hashlib.sha256(data.read_bytes()).hexdigest()!=receipt['csv_sha256']:raise ValueError('anonymous CSV digest changed')
    rows=list(csv.DictReader(data.open(encoding='utf-8',newline='')))
    groups={}
    for row in rows:
        if row['split']!='final' or row['arm']!='selected':continue
        if row['submission_sha256']!=receipt['submission_sha256']:raise ValueError('submission mismatch')
        key=row['task'],row['window'],int(row['independent_repeat'])
        groups.setdefault(key,[]).append(row)
    tasks={}
    for task in sorted({k[0] for k in groups}):
        windows={}
        for window in ('primary','stability_recheck'):
            processes=[]
            for repeat in range(3):
                cases=groups.get((task,window,repeat))
                if cases is None:continue
                if len(cases)!=8 or len({r['case_id'] for r in cases})!=8:raise ValueError('partial or duplicate shape set')
                if len({r['process'] for r in cases})!=1:raise ValueError('mixed independent process')
                ratios=[];stable=True;correct=True
                for r in cases:
                    correct=correct and flag(r['correct']) and flag(r['task_entire_collection_correct'])
                    stable=stable and flag(r['stable']) and flag(r['calibration_stable'])
                    if not r['reference_wall_median_us'] or not r['candidate_wall_median_us']:
                        stable=False;continue
                    ratio=float(r['reference_wall_median_us'])/float(r['candidate_wall_median_us'])
                    if not math.isclose(ratio,float(r['ratio']),rel_tol=1e-12,abs_tol=1e-12):raise ValueError('ratio differs from medians')
                    ratios.append(ratio)
                complete=len(ratios)==8
                value=math.exp(sum(map(math.log,ratios))/8) if complete else None
                processes.append({'repeat':repeat,'correct':correct,'complete':complete,'stable':stable,
                                  'geomean':value,'minimum_speedup':min(ratios) if complete else None})
            windows[window]=processes
        primary=windows['primary'];recheck=windows['stability_recheck']
        correct=len(primary)==3 and all(r['correct'] and r['complete'] for r in primary)
        unstable=any(not r['stable'] for r in primary)
        chosen=recheck if unstable else primary
        eligible=correct and len(chosen)==3 and all(r['correct'] and r['complete'] and r['stable'] for r in chosen)
        tasks[task]={'correct':correct and all(r['correct'] for r in recheck),
            'qualified':eligible,'accepted_window':('stability_recheck' if unstable else 'primary') if eligible else None,
            'over_1_2':eligible and all(r['geomean']>=1.2 for r in chosen),'windows':windows}
    if not set(BASIC)<=set(tasks):raise ValueError('missing basic task')
    basics=[tasks[k] for k in BASIC]
    result={'source':'independent standard-library recomputation of complete shape-set medians',
        'submission_sha256':receipt['submission_sha256'],'tasks':tasks,
        'basic_correct':sum(r['correct'] for r in basics),'basic_speedup_qualified':sum(r['over_1_2'] for r in basics),
        'M2_project_passed':all(r['correct'] for r in basics) and sum(r['over_1_2'] for r in basics)>=3,
        'mentor_signed':False,'candidate_or_model_calls':0}
    expected=json.loads((root/'result.json').read_bytes())
    if (result['basic_correct'],result['basic_speedup_qualified'],result['M2_project_passed'])!=(expected['basic_correct'],expected['basic_speedup_qualified'],expected['project_M2_passed']):
        raise ValueError('recomputed M2 differs from the published result')
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    cli.add_argument('--output',type=Path);args=cli.parse_args();result=recompute(args.directory)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.output:args.output.write_text(text,encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='tasks'},ensure_ascii=False))


if __name__=='__main__':main()
