"""Verify the one-shot cooperative cohort, costs and preregistered retention criteria."""
import argparse
import csv
import json
from pathlib import Path

from agent.generation import read,RUNS
from agent.source_scoring import bound,receipt
from analysis.body_results import compare


def usage(folder):
    totals=dict(calls=0,input_tokens=0,output_tokens=0,thinking_tokens=0,thinking_missing=0,seconds=0.)
    for f in sorted(folder.rglob('request-state.json')):
        r=read(f)
        for key in ('request','response'):
            if key+'_sha256' in r and receipt(f.with_name(key+'.json'))['sha256']!=r[key+'_sha256']:
                raise ValueError('changed model evidence')
        totals['calls']+=1;values=r.get('usage',{})
        if not values and f.with_name('response.json').exists():values=read(f.with_name('response.json')).get('usage',{})
        totals['input_tokens']+=values.get('prompt_tokens',0);totals['output_tokens']+=values.get('completion_tokens',0)
        think=values.get('reasoning_tokens',values.get('completion_tokens_details',{}).get('reasoning_tokens'))
        if isinstance(think,int):totals['thinking_tokens']+=think
        else:totals['thinking_missing']+=1
        totals['seconds']+=r.get('seconds',0)
    return totals


def score(ref,shape,device):
    report=read(bound(ref))
    if report['status']!='provisional_pass' or report['device']!=device:raise ValueError('incorrect or different-device score')
    s,=[s for s in report['timing']['shapes'] if s['shape_id']==shape]
    return dict(candidate=report['source_candidate_id'],us=s['candidate']['wall_group_mean_us']['median_us'],
                torch_us=s['reference']['wall_group_mean_us']['median_us'],vs_torch=s['wall_speedup'],
                checks=len(report['correctness']['cases']),source_hash=report['source_hash'])


def summarize(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']));device=read(root/'device.json')
    amendments=[read(f) for f in root.glob('adapter*/amendment.json')]
    for a in amendments:bound(a['replacement'])
    timing_eligible=not any(a.get('timing_comparison_eligible') is False for a in amendments)
    for r in plan['code']+plan['A_code']+plan['generation_configs']+[plan['source_plan'],plan['F'],plan['model']]:bound(r)
    arms=[];rows=[];total=0;all_delivered=True;ceiling_tasks=[];equivalence=True
    generation_complete=True
    for case in plan['cases']:
        task=case['task'];item=dict(task=task,arms={})
        for arm in ('A','B'):
            folder=root/task/arm;generation=RUNS/case['runs'][arm]['run'];calls=usage(generation)
            optim=usage(folder);total+=calls['calls']+optim['calls']
            if calls['calls']>2 or optim['calls']>4:raise ValueError('request limit exceeded')
            detail=dict(generation_cost=calls,optimization_cost=optim,status='running',native_reference_repeat_seconds=0.)
            item['arms'][arm]=detail
            resultfile=folder/('effective-result.json' if arm=='A' else 'result.json')
            if (folder/'recovered-result.json').exists():resultfile=folder/'recovered-result.json'
            if resultfile.exists():
                r=read(resultfile);detail.update(status=r['status'],seconds=r['seconds'])
                if r['status']!='delivered':all_delivered=False
            else:r=None;all_delivered=False;generation_complete=False
            for sh in case['shapes']:
                rec=dict(task=task,shape=sh,arm=arm,status=detail['status'],g0=None,final=None,turns=[])
                path=folder/sh/('effective-result.json' if arm=='A' else 'result.json')
                if path.exists():
                    q=read(path);g0=score(q['baseline'],sh,device);final=score(q['evaluation'],sh,device)
                    if g0['candidate']!=q['g0'] or final['candidate']!=q['selected']:raise ValueError('selection mismatch')
                    native=q.get('native_reference_repeat_seconds',0.);detail['native_reference_repeat_seconds']+=native
                    rec.update(g0=g0,final=final,new_candidate=q['new_candidate'],evidence=receipt(path))
                    for number,turn in enumerate(q['history'],1):
                        tpath=folder/sh/str(number)/'turn.json'
                        if turn.get('adapter_correction'):tpath=tpath.parent/'adapter-correction/turn.json'
                        if read(tpath)!=turn:raise ValueError('turn differs from final result')
                        own=usage(folder/sh/str(number))
                        if own['calls']!=1:raise ValueError('missing model request')
                        data={k:turn[k] for k in ('phase','parent','action','error','metrics','iqr','controller_transforms') if k in turn}
                        data['cost']=own
                        if turn.get('evaluation') and read(bound(turn['evaluation']))['status']=='provisional_pass':
                            data['score']=score(turn['evaluation'],sh,device)
                        rec['turns'].append(data)
                    if len(rec['turns'])>2:raise ValueError('shape request overflow')
                rows.append(rec)
        compare_path=root/task/'comparison/result.json'
        if (compare_path.parent/'recovered-result.json').exists():compare_path=compare_path.parent/'recovered-result.json'
        if compare_path.exists():
            c=read(compare_path);item['comparison']=c
            if c['status']=='complete':
                if c['ceiling_shapes']:ceiling_tasks.append(task)
                if set(c['equivalent_shapes'])!=set(case['shapes']):equivalence=False
                for sh in case['shapes']:
                    q=c['shapes'][sh]
                    for label,p in q['pairs'].items():
                        if 'independent' in p:
                            other=q[label]
                            verdict=compare(p['independent'],other,q['B'],sh,device['pci_bus_id'])
                            if verdict!=p['verdict']:raise ValueError('changed comparison verdict')
                    for rec in rows:
                        if rec['task']==task and rec['shape']==sh:rec['F']=score(c['F_evaluation'],sh,device)
            else:equivalence=False
        else:equivalence=False;generation_complete=False
        if all('seconds' in item['arms'][arm] for arm in ('A','B')):
            a,b=[item['arms'][k] for k in ('A','B')]
            item['ratio_B_A']=b['seconds']/a['seconds']
            adjusted=a['seconds']-a['native_reference_repeat_seconds']
            item['descriptive_ratio_without_A_native_repeat']=b['seconds']/adjusted if adjusted>0 else None
        arms.append(item)
    if total>36:raise ValueError('cohort request overflow')
    def count(arm,kind):
        return sum((any(t['phase']=='timed' for t in r['turns']) if kind=='coverage' else
                    any(t.get('metrics',{}).get('wall_vs_g0',0)>=1.03 and t.get('iqr',1)<=.1 for t in r['turns']))
                   for r in rows if r['arm']==arm)
    coverage={a:count(a,'coverage') for a in ('A','B')};gains={a:count(a,'gains') for a in ('A','B')}
    seconds={a:sum(r['arms'][a].get('seconds',0) for r in arms) for a in ('A','B')}
    faster=sum(r['arms']['B'].get('seconds',float('inf'))<r['arms']['A'].get('seconds',0) for r in arms)
    time_pass=(timing_eligible and generation_complete and all_delivered and equivalence and coverage['B']>=coverage['A'] and
               gains['B']>=gains['A'] and gains['B']>0 and seconds['B']<=.8*seconds['A'] and faster>=2)
    return dict(cases=rows,tasks=arms,calls=total,coverage=coverage,gains=gains,seconds=seconds,
                time_condition=bool(time_pass),ceiling_condition=all_delivered and len(set(ceiling_tasks))>=2,
                ceiling_tasks=ceiling_tasks,completed=generation_complete,timing_comparison_eligible=timing_eligible,
                amendments=amendments,formal_performance_eligible=False)


def tables(data,root):
    fields=('task','shape','arm','status','g0_us','final_us','torch_us','F_us','new_candidate','phases','calls','input_tokens','output_tokens','evidence')
    with (root/'shapes.csv').open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');w.writeheader()
        for r in data['cases']:
            w.writerow(dict(task=r['task'],shape=r['shape'],arm=r['arm'],status=r['status'],g0_us=(r.get('g0') or {}).get('us'),
                final_us=(r.get('final') or {}).get('us'),torch_us=(r.get('final') or {}).get('torch_us'),F_us=r.get('F',{}).get('us'),
                new_candidate=r.get('new_candidate',False),phases='|'.join(t['phase'] for t in r['turns']),
                calls=sum(t['cost']['calls'] for t in r['turns']),input_tokens=sum(t['cost']['input_tokens'] for t in r['turns']),
                output_tokens=sum(t['cost']['output_tokens'] for t in r['turns']),evidence=r.get('evidence',{}).get('path')))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--export',action='store_true')
    args=cli.parse_args();d=summarize(args.root.resolve())
    if args.export:tables(d,args.root.resolve())
    print(json.dumps(d,ensure_ascii=False,indent=2))
