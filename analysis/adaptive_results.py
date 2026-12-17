"""Verify target-only development evidence, real model costs and independent pairs."""
import argparse
import csv
import json
import statistics
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound,receipt
from agent.backend import comparison_summary
from optimization.shape_gates import assess_windows


def sample(ref,shape,device):
    r=read(bound(ref));measured=[s['shape_id'] for s in r.get('timing',{}).get('shapes',[])]
    if measured!=[shape] or r['timing_scope']['measured']!=[shape] or r['timing_scope']['authorized_shape']!=shape:
        raise ValueError('performance scope differs from authorized single point')
    if r['device']!=device or r['status']!='provisional_pass':raise ValueError('invalid candidate score')
    s=r['timing']['shapes'][0]
    wall=s['candidate']['wall_group_mean_us'];q=statistics.quantiles(wall['samples_us'],n=4,method='inclusive')
    return dict(candidate=r['source_candidate_id'],us=s['candidate']['wall_group_mean_us']['median_us'],
                relative_iqr=(q[2]-q[0])/wall['median_us'],
                torch_us=s['reference']['wall_group_mean_us']['median_us'],vs_torch=s['wall_speedup'],
                checks=len(r['correctness']['cases']),source_hash=r['source_hash'],evidence=ref)


def cost_files(files):
    total=dict(calls=0,input_tokens=0,output_tokens=0,thinking_tokens=0,thinking_missing=0,request_seconds=0.,unknown=0)
    for f in sorted(files):
        r=read(f)
        for k in ('request','response'):
            if k+'_sha256' in r and receipt(f.with_name(k+'.json'))['sha256']!=r[k+'_sha256']:raise ValueError('model evidence changed')
        total['calls']+=1
        if r['status'] not in ('parsed','invalid_response'):total['unknown']+=1
        usage=r.get('usage',{})
        if not usage and f.with_name('response.json').exists():usage=read(f.with_name('response.json')).get('usage',{})
        total['input_tokens']+=usage.get('prompt_tokens',0);total['output_tokens']+=usage.get('completion_tokens',0)
        think=usage.get('reasoning_tokens',usage.get('completion_tokens_details',{}).get('reasoning_tokens'))
        if think is None:total['thinking_missing']+=1
        else:total['thinking_tokens']+=think
        total['request_seconds']+=r.get('seconds',0.)
    return total


def costs(work):
    return cost_files(work.glob('*/request-state.json'))


def independent(trial,shape,device):
    for run in trial['runs']:
        raw=read(bound(run['report']))
        if (raw['device']!=device or [s['shape_id'] for s in raw['timing']['shapes']]!=[shape]
                or comparison_summary({**raw,'full_shape_ids':[shape]})!=run['summary']):
            raise ValueError('independent target/device/summary changed')
    verdict=assess_windows(trial['runs'],[shape])
    if verdict!=trial['decision']:raise ValueError('independent gate changed')
    return dict(**verdict['shapes'][shape],gates=verdict['gates'],
                windows=[dict(label=r['label'],**r['summary']['shapes'][shape],evidence=r['report']) for r in trial['runs']])


def summarize(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']));device=read(root/'device.json')
    for r in plan['code']+[plan['release'],plan['model']]:bound(r)
    for f in root.glob('adapter*/change.json'):bound(read(f)['code'])
    rows=[];ledger=[json.loads(l) for l in (root/'cost.jsonl').read_text().splitlines() if l.strip()]
    for spec in plan['cases']:
        folder=root/spec['task'];cost=costs(folder)
        if cost['calls']>2:raise ValueError('per-shape request budget exceeded')
        old_folder=bound(spec['A_result']).parent
        old_files=list(old_folder.glob('*/request-state.json'))
        effective=[f for f in old_files if not (spec['task']=='matmul_v1' and f.parent.name=='2')]
        row=dict(task=spec['task'],shape=spec['shape'],dims=spec['dims'],cost=cost,status='not_completed',
                 old_actual_costs=cost_files(old_files),old_effective_costs=cost_files(effective))
        rows.append(row)
        if not (folder/'identities.json').exists():continue
        ids=read(folder/'identities.json')
        row['baselines']={k:sample(ref,spec['shape'],device) for k,ref in ids['reports'].items()}
        if row['baselines']['G0']['candidate']!=spec['g0'] or row['baselines']['A']['candidate']!=spec['A']:
            raise ValueError('not the authorized G0/A implementation')
        old=read(bound(spec['A_result']));row['old_phases']=[h['phase'] for h in old['history']]
        turns=[]
        for f in sorted(folder.glob('*/turn.json')):
            r=read(f);number=int(f.parent.name);request=read(f.with_name('request.json'))
            payload=json.loads(request['messages'][1]['content']);required=request['structured_outputs']['json']['required']
            if (set(required)!={'action','hypothesis','body','edits'} or payload['task']!=spec['task']
                    or payload['target']!=spec['shape'] or payload['parent_id']!=r['parent']):
                raise ValueError('schema or actual parent/shape binding drift')
            if any(k in payload for k in ('F','A','F_score','opponent_source','g0')):raise ValueError('unapproved opponent or repeated full source context')
            item={k:r[k] for k in ('round','phase','parent','action','hypothesis','error','metrics','iqr','duplicate_of','hardware','numeric_examples') if k in r}
            if r.get('evaluation') and read(bound(r['evaluation']))['status']=='provisional_pass':
                item['score']=sample(r['evaluation'],spec['shape'],device)
            if r.get('pair'):
                p=r['pair'];raw=read(bound(p['report']))
                if comparison_summary({**raw,'full_shape_ids':[spec['shape']]})!=p['summary']:
                    raise ValueError('paired summary changed')
                if [s['shape_id'] for s in raw['timing']['shapes']]!=[spec['shape']]:raise ValueError('out-of-scope pair')
            turns.append(item)
        row['turns']=turns
        if (folder/'result.json').exists():
            result=read(folder/'result.json');row.update(status='complete',selected=result['selected'],
                 final=sample(result['evaluation'],spec['shape'],device),optimization_seconds=result['optimization_seconds'],
                 total_seconds=result['total_seconds'],evidence=receipt(folder/'result.json'))
            comparisons={}
            for name,value in result['comparisons'].items():
                item=dict(status=value['status'])
                if 'screen' in value:item['screen_speedup']=value['screen']['summary']['shapes'][spec['shape']]['speedup']
                if 'independent' in value:
                    item.update(independent(value['independent'],spec['shape'],device))
                comparisons[name]=item
            if result['selected']==spec['g0']:comparisons.setdefault('G0',dict(status='same_source'))
            if result['selected']==spec['A']:comparisons.setdefault('A',dict(status='same_source'))
            extra=folder/'idle-F-recheck.json'
            if extra.exists():
                check=read(extra)
                if check['b']!=result['selected'] or check['a']!=row['baselines']['F']['candidate']:
                    raise ValueError('supplemental opponents changed')
                comparisons['F']=dict(**independent(check,spec['shape'],device),evidence=receipt(extra),
                                      original_baseline_noisy=True)
            row['comparisons']=comparisons
            row['stop_reason']=('budget_exhausted_retained_G0' if result['selected']==spec['g0'] and cost['calls']==2
                                else turns[-1]['phase'] if turns and turns[-1]['phase'] in ('stop','source_duplicate','graph_duplicate')
                                else 'budget_exhausted' if cost['calls']==2 else 'completed')
        spans=[s for s in ledger if s['context']==dict(task=spec['task'],shape=spec['shape'])]
        row['stages']={name:sum(s['seconds'] for s in spans if s['kind']==name) for name in
          ('compile','verify_and_timing','static_instruction_inspection','model_wait_and_request','target_paired_timing')}
        row['stage_note']='nested spans overlap; do not add. Raw optimization_seconds includes baseline remeasurement. Interrupted runs are not end-to-end comparable.'
        row['compile_cache_hits']=sum(s.get('facts',{}).get('cache_hit',False) for s in spans if s['kind']=='compile')
        row['active_point_segments']=[{k:s[k] for k in ('start_unix','end_unix','seconds','status')} for s in spans if s['kind']=='development_point']
    actual=sum(r['cost']['calls'] for r in rows)
    if actual>6:raise ValueError('batch exceeds six new requests')
    old_effective={k:sum(r['old_effective_costs'][k] for r in rows) for k in rows[0]['old_effective_costs']}
    return dict(kind='three-point development test',device=device,cases=rows,calls=actual,
                old_actual_costs=read(root/'offline.json')['old_actual_costs'],old_effective_calls=5,
                old_effective_costs=old_effective,production_changed=False,
                time_comparability='not_comparable',time_reason='MatMul interrupted baseline handoff; old/new scorer timing scope differs; only real dispatched request costs are descriptive comparisons',
                offline_edits=receipt(root/'offline-edits/replay.json') if (root/'offline-edits/replay.json').exists() else None)


def export(data,root):
    fields=('task','shape','dims','status','selected','G0_us','A_us','F_us','F_relative_iqr','first_us','final_us','torch_us','phases','calls',
            'input_tokens','output_tokens','thinking_tokens','request_seconds','optimization_seconds','total_seconds',
            'G0_verdict','A_verdict','F_verdict','F_confirm_speedups','stop_reason','evidence')
    with (root/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in data['cases']:
            item=dict(task=r['task'],shape=r['shape'],dims='x'.join(map(str,r['dims'])),status=r['status'],
                      selected=r.get('selected'),stop_reason=r.get('stop_reason'),**r['cost'])
            item={k:v for k,v in item.items() if k in fields}
            for name,b in r.get('baselines',{}).items():item[name+'_us']=b['us']
            item['F_relative_iqr']=r.get('baselines',{}).get('F',{}).get('relative_iqr')
            turns=r.get('turns',[]);item['phases']='|'.join(t['phase'] for t in turns)
            if turns and turns[0].get('score'):item['first_us']=turns[0]['score']['us']
            if r.get('final'):item.update(final_us=r['final']['us'],torch_us=r['final']['torch_us'])
            for key in ('optimization_seconds','total_seconds'):item[key]=r.get(key)
            for name in ('G0','A','F'):item[name+'_verdict']=r.get('comparisons',{}).get(name,{}).get('status','not_run')
            item['F_confirm_speedups']='|'.join(str(v) for v in r.get('comparisons',{}).get('F',{}).get('speedups',[]))
            item['evidence']=r.get('evidence',{}).get('path');writer.writerow(item)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--export',action='store_true')
    a=cli.parse_args();data=summarize(a.root.resolve())
    if a.export:export(data,a.root.resolve())
    print(json.dumps(data,ensure_ascii=False,indent=2))
