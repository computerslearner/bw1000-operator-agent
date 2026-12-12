"""Recompute EGG MatMul public results from raw group means, without a GPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def geometric(values):
    values=list(values)
    return math.exp(statistics.mean(map(math.log,values))) if values and all(v>0 and math.isfinite(v) for v in values) else None


def relative_iqr(values):
    q=statistics.quantiles(values,n=4,method='inclusive')
    return (q[2]-q[0])/statistics.median(values)


def raw_pair(pair):
    if pair.get('identity'):
        if pair['speedup']!=1.:raise ValueError('identity comparison is not exactly one')
        return 1.,True,None,None
    if pair.get('status')!='measured':return None,False,None,None
    raw=pair['raw'];samples=[raw[a]['samples_us'] for a in ('reference','candidate')]
    if any(len(v)!=9 or any(not math.isfinite(x) or x<=0 for x in v) for v in samples):
        raise ValueError('missing positive nine-group complete-call samples')
    medians=[statistics.median(v) for v in samples]
    ratio=medians[0]/medians[1]
    if not math.isclose(ratio,pair['speedup'],rel_tol=1e-12):raise ValueError('declared pair differs from raw samples')
    return ratio,max(map(relative_iqr,samples))<=.1,medians[0],medians[1]


def shape_result(results,sid,name,*,symmetric_gate=False):
    ratios=[];stable=[];gains=[];left=[];right=[];identical=[]
    for result in results:
        row=result['rows'][sid];p=row['pairs'][name]
        ratio,quiet,a,b=raw_pair(p)
        if ratio is None:continue
        ratios.append(ratio)
        identical.append(p.get('identity',False))
        if a is not None:left.append(a);right.append(b)
        # Independently reconstruct the A/A gate before trusting its declared flag.
        calibrated={}
        for role,calibration in row['calibration'].items():
            drifts=[];valid=[]
            if len(calibration['controls'])!=2:raise ValueError('two A/A pairs required')
            for control in calibration['controls']:
                vals=[control[arm]['samples_us'] for arm in ('reference','candidate')]
                if any(not v or any(x<=0 or not math.isfinite(x) for x in v) for v in vals):
                    raise ValueError('invalid A/A samples')
                computed=statistics.median(vals[0])/statistics.median(vals[1])
                if not math.isclose(computed,control['speedup'],rel_tol=1e-12):
                    raise ValueError('A/A ratio differs from raw samples')
                drift=max(computed,1/computed)-1 if symmetric_gate else abs(computed-1)
                drifts.append(drift);valid.append(drift<=.1 and max(map(relative_iqr,vals))<=.1)
            gain=max(.03,3*max(drifts))
            if not math.isclose(gain,calibration['gate']['minimum_gain'],rel_tol=1e-12):
                raise ValueError('A/A minimum gain differs from raw controls')
            if all(valid)!=calibration['gate']['passed']:raise ValueError('A/A stable flag differs')
            calibrated[role]=(all(valid),gain)
        relevant=[calibrated[r] for r in name.split('_')]
        computed_gain=max(x[1] for x in relevant)
        if not math.isclose(computed_gain,p['gain'],rel_tol=1e-12):raise ValueError('pair gain differs from A/A gate')
        expected_stable=True if p.get('identity') else quiet and all(x[0] for x in relevant)
        if expected_stable!=p['stable']:raise ValueError('pair stable flag differs from raw samples/controls')
        stable.append(expected_stable);gains.append(computed_gain)
    complete=len(ratios)==3
    span=max(ratios)/min(ratios)-1 if ratios else None
    confirmed=complete and all(stable) and span<=.1
    if identical and all(identical):verdict='source_identity'
    elif not confirmed:verdict='unconfirmed'
    elif all(r>=1+g for r,g in zip(ratios,gains)):verdict='win'
    elif all(r<=1/(1+g) for r,g in zip(ratios,gains)):verdict='loss'
    elif all(1/(1+g)<=r<=1+g for r,g in zip(ratios,gains)):verdict='tie'
    else:verdict='mixed'
    return {'speedup':geometric(ratios),'process_ratios':ratios,'stable':confirmed,'verdict':verdict,
            'ratio_span':span,'reference_us':statistics.median(left) if left else None,
            'candidate_us':statistics.median(right) if right else None,'gains':gains}


def summarize(directory):
    directory=Path(directory);spec=json.loads((directory/'protocol.json').read_bytes())
    results=[]
    for repeat in range(3):
        p=directory/'runs'/str(repeat)/'published/result.json'
        if not p.exists():continue
        result=json.loads(p.read_bytes())
        if result['status']!='completed':continue
        if result['device']['pci_bus_id']!=spec['pci']:raise ValueError('physical card differs')
        if set(result['rows'])!={r['shape_id'] for r in spec['shapes']}:raise ValueError('shape coverage differs')
        results.append(result)
    rows=[]
    for shape in spec['shapes']:
        sid=shape['shape_id']
        checks=[c['passed'] for r in results for c in r['rows'][sid]['checks'].values()]
        for name in spec['pairs']:
            rows.append({**shape,'pair':name,'correctness':len(results)==3 and all(checks),
                         **shape_result(results,sid,name,symmetric_gate=spec.get('calibration_version')=='symmetric-v1')})
    groups={'small':lambda r:r.get('tier')=='small','medium':lambda r:r.get('tier')=='medium',
            'large':lambda r:r.get('tier')=='large','primary12':lambda r:r.get('tier') in ('small','medium','large'),
            'original8':lambda r:r['shape_id'].startswith('D'),'tail2':lambda r:r['shape_id'].startswith('T'),
            'all22':lambda r:True}
    scopes={}
    for group,predicate in groups.items():
        scopes[group]={}
        for name in spec['pairs']:
            selected=[r for r in rows if r['pair']==name and predicate(r)]
            values=[r['speedup'] for r in selected]
            complete=bool(values) and all(v is not None for v in values)
            stable=complete and all(r['stable'] and r['correctness'] for r in selected)
            scopes[group][name]={'points':len(selected),'descriptive_geomean':geometric(values) if complete else None,
                 'stable_geomean':geometric(values) if stable else None,'all_correct':all(r['correctness'] for r in selected),
                 'unconfirmed':[r['shape_id'] for r in selected if not r['stable']],
                 'worst_time_regression':max([max(0,1/v-1) for v in values] or [0]) if complete else None}
    return {'processes':len(results),'pci':spec['pci'],'scope':spec.get('scope',spec.get('note')),'scopes':scopes,'rows':rows}


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();data=summarize(a.directory)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    csv_path=a.output.with_suffix('.csv')
    fields=['shape_id','tier','M','N','K','pair','correctness','speedup','stable','verdict','reference_us','candidate_us','ratio_span']
    with csv_path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(data['rows'])
    print(json.dumps({'processes':data['processes'],'scopes':data['scopes']},ensure_ascii=False))


if __name__=='__main__':main()
