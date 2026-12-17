"""Audit adaptive-03 source lineage, actual requests, target-only scores and pairs."""
import argparse
import csv
import json
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound,receipt
from agent.backend import comparison_summary
import statistics


def sample(ref,shape,device):
    r=read(bound(ref));measured=[s['shape_id'] for s in r.get('timing',{}).get('shapes',[])]
    if measured!=[shape] or r.get('timing_scope',{}).get('measured')!=[shape] or r.get('device')!=device:
        raise ValueError('target/device score scope changed')
    s=r['timing']['shapes'][0];wall=s['candidate']['wall_group_mean_us'];q=statistics.quantiles(wall['samples_us'],n=4,method='inclusive')
    return dict(candidate=r['source_candidate_id'],us=wall['median_us'],torch_us=s['reference']['wall_group_mean_us']['median_us'],
                relative_iqr=(q[2]-q[0])/wall['median_us'],source_hash=r['source_hash'],evidence=ref)


def cost_files(files):
    total=dict(calls=0,input_tokens=0,output_tokens=0,thinking_tokens=0,thinking_missing=0,request_seconds=0.,unknown=0)
    for path in files:
        state=read(path);usage=state.get('usage',{});total['calls']+=1
        total['input_tokens']+=usage.get('prompt_tokens',0);total['output_tokens']+=usage.get('completion_tokens',0)
        think=usage.get('reasoning_tokens',usage.get('completion_tokens_details',{}).get('reasoning_tokens'))
        if think is None:total['thinking_missing']+=1
        else:total['thinking_tokens']+=think
        total['request_seconds']+=state.get('seconds',0.)
        if state.get('status') not in ('parsed','invalid_response'):total['unknown']+=1
    return total


def costs(folder):return cost_files(folder.glob('*/request-state.json'))


def independent(trial,shape,device):
    for run in trial['runs']:
        raw=read(bound(run['report']))
        if raw['device']!=device or [s['shape_id'] for s in raw['timing']['shapes']]!=[shape]:raise ValueError('independent scope changed')
    verdict=trial['decision']['shapes'][shape]
    return dict(status=verdict['status'],speedups=verdict['speedups'],relative_iqrs=verdict['relative_iqrs'],gates=trial['decision']['gates'],windows=trial['runs'])


def comparisons(values,shape,device):
    output={}
    for name,value in values.items():
        item={k:value[k] for k in ('status','a','b','reused_same_graph_pair') if k in value}
        if value.get('screen'):
            trial=value['screen'];raw=read(bound(trial['report']))
            if (raw['device']!=device or [s['shape_id'] for s in raw['timing']['shapes']]!=[shape]
                or comparison_summary({**raw,'full_shape_ids':[shape]})!=trial['summary']):raise ValueError('screen binding changed')
            item.update(screen=trial,screen_speedup=trial['summary']['shapes'][shape]['speedup'])
        if value.get('independent'):item['independent']=independent(value['independent'],shape,device)
        output[name]=item
    return output


def summarize(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']));device=read(root/'device.json')
    for ref in plan['code']+[plan['g0_origin'],plan['history_origin'],plan['shape_registry'],plan['model'],plan['release']]:bound(ref)
    registry=plan['target_registry_json']
    if __import__('hashlib').sha256(registry.encode()).hexdigest()!=plan['target_registry_sha256']:raise ValueError('target registry hash changed')
    spans=[json.loads(l) for l in (root/'cost.jsonl').read_text().splitlines() if l.strip()]
    rows=[]
    for spec in plan['cases']:
        task,shape=spec['task'],spec['shape'];folder=root/task;cost=costs(folder)
        if cost['calls']>2:raise ValueError('new per-point request limit exceeded')
        row=dict(task=task,shape=shape,dims=spec['dims'],new_cost=cost,status='incomplete',turns=[])
        if (folder/'identities.json').exists():
            ids=read(folder/'identities.json')
            if ids['device']!=device:raise ValueError('cross-card point')
            row['baselines']={name:sample(ref,shape,device) for name,ref in ids['reports'].items()}
            if row['baselines']['G0']['candidate']!=spec['g0'] or row['baselines']['A']['candidate']!=spec['A']:
                raise ValueError('starting or old-A candidate changed')
        turns=[]
        for file in sorted(folder.glob('*/turn.json')):
            value=read(file);entry={k:value[k] for k in ('round','parent','phase','candidate','source_origin','decision','error','numeric_examples','selected_as_parent','source_key') if k in value}
            if value.get('mutation'):
                entry['mutation']=value['mutation']
                if value['mutation']['g0_sha256']!=row['baselines']['G0']['source_hash']:raise ValueError('transform did not use actual G0')
            if file.with_name('request.json').exists():
                request=read(file.with_name('request.json'));required=request['structured_outputs']['json']['required']
                packet=json.loads(request['messages'][1]['content'])
                if set(required)!={'choice','hypothesis'} or packet['parent_id']!=value['parent'] or packet['target']!=shape:
                    raise ValueError('wire contract or parent binding changed')
                if any(k in packet for k in ('F','A','F_score','opponent_source','g0','editable_body')):raise ValueError('external or duplicate full source context')
                entry['request']=receipt(file.with_name('request.json'))
            elif task!='matmul_v1' or value['round']!=1 or value['source_origin']!='historical_model_proposal':
                raise ValueError('missing new dispatch')
            if value.get('evaluation'):
                score=read(bound(value['evaluation']))
                if score['status']=='provisional_pass':entry['score']=sample(value['evaluation'],shape,device)
            if value.get('pair'):entry['vs_parent']=comparisons(dict(parent=dict(status='screen',screen=value['pair'])),shape,device)['parent']
            entry['evidence']=receipt(file);turns.append(entry)
        if len(turns)>2:raise ValueError('proposal count exceeded')
        row['turns']=turns
        if (folder/'result.json').exists():
            result=read(folder/'result.json');row.update(status='complete',selected=result['selected'],screen_selected=result['screen_selected'],
                final=sample(result['evaluation'],shape,device),comparisons=comparisons(result['comparisons'],shape,device),
                round2_comparisons=comparisons(result['round2_comparisons'],shape,device),
                main_active_seconds=result['main_active_seconds'],including_confirmation_seconds=result['including_confirmation_seconds'],
                final_is_independently_confirmed=result['final_is_independently_confirmed'],evidence=receipt(folder/'result.json'))
            row['final_confirmed_against']=[name for name,value in row['comparisons'].items() if value.get('independent',{}).get('status')=='gain']
            row['final_unconfirmed_against']=[name for name,value in row['comparisons'].items() if value.get('screen') and not value.get('independent')]
            row['final_unconfirmed_reason']={name:('screen below 3% gain gate; independent confirmation intentionally not dispatched'
                if row['comparisons'][name].get('screen_speedup',0)<1.03 else 'no independent decision') for name in row['final_unconfirmed_against']}
            first=turns[0];second=turns[-1]
            direct=row['round2_comparisons'].get('round1',{})
            if len(turns)<2:contribution='duplicate_or_stopped_before_second_proposal'
            elif second.get('score') and not first.get('score'):contribution='repair_to_correctness_only'
            elif not second.get('score'):contribution='second_not_correct_or_unmeasured'
            elif first.get('score'):
                first_ratio=first.get('vs_parent',{}).get('screen_speedup')
                if direct.get('independent',{}).get('status')=='gain':
                    contribution='second_improves_correct_first'
                elif first_ratio and first_ratio>=1:
                    contribution='correct_first_retained_second_regressed'
                else:
                    contribution='recovery_after_regressed_first'
            else:contribution='not_established'
            row['round_contribution']=contribution
        stages=[s for s in spans if s['context']==dict(task=task,shape=shape)]
        row['stage_seconds']={kind:sum(s['seconds'] for s in stages if s['kind']==kind) for kind in
             ('fresh_G0_reference','compile','verify_and_timing','model_wait_and_request','static_instruction_inspection','target_paired_timing')}
        row['activity_segments']=[{k:s[k] for k in ('start_unix','end_unix','seconds','status')} for s in stages if s['kind']=='development_point']
        row['stage_note']='nested phases overlap; closed development segments and independent confirmations are separately auditable, do not sum nested phases'
        row['compile_cache_hits']=sum(s.get('facts',{}).get('cache_hit',False) for s in stages if s['kind']=='compile')
        rows.append(row)
    calls=sum(r['new_cost']['calls'] for r in rows)
    if calls>6:raise ValueError('batch new request limit exceeded')
    old_states=[]
    for spec in plan['cases']:
        old_folder=bound(plan['history_origin']).parent/spec['task']
        old_states.extend(old_folder.glob('*/request-state.json'))
    return dict(kind='adaptive-03 three-point development only',device=device,cases=rows,new_calls=calls,
        new_cost={k:sum(r['new_cost'][k] for r in rows) for k in rows[0]['new_cost']},
        historical_adaptive02_cost=cost_files(old_states),historical_reuse_new_calls=0,
        prior_adaptive01_cost=read(root/'offline.json')['old_adaptive01_actual_costs'],
        time_comparability='not_a_matched_time_control; historical reuse is not new-model speedup',
        no_new_generation=True,production_changed=False,offline=receipt(root/'offline.json'))


def export(data,root):
    fields=['task','shape','dims','status','G0_us','A_us','F_us','first_phase','first_us','second_phase','second_us','final_us','torch_us',
            'selected','round_contribution','new_calls','new_input_tokens','new_output_tokens','new_thinking_tokens','new_request_seconds',
            'G0_verdict','A_verdict','F_verdict','round1_verdict','final_confirmed_against','final_unconfirmed_against','main_active_seconds','including_confirmation_seconds','evidence']
    with (root/'summary.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for r in data['cases']:
            value=dict(task=r['task'],shape=r['shape'],dims='x'.join(map(str,r['dims'])),status=r['status'])
            for name,v in r.get('baselines',{}).items():value[name+'_us']=v['us']
            for label,v in zip(('first','second'),r['turns']):value.update({label+'_phase':v['phase'],label+'_us':v.get('score',{}).get('us')})
            if r.get('final'):value.update(final_us=r['final']['us'],torch_us=r['final']['torch_us'])
            for k in ('selected','round_contribution','main_active_seconds','including_confirmation_seconds'):value[k]=r.get(k)
            for k in ('calls','input_tokens','output_tokens','thinking_tokens','request_seconds'):value['new_'+k]=r['new_cost'][k]
            for name in ('G0','A','F','round1'):value[name+'_verdict']=r.get('comparisons',{}).get(name,{}).get('status','not_run')
            value['final_confirmed_against']='|'.join(r.get('final_confirmed_against',[]));value['final_unconfirmed_against']='|'.join(r.get('final_unconfirmed_against',[]))
            value['evidence']=r.get('evidence',{}).get('path');writer.writerow(value)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--export',action='store_true')
    args=cli.parse_args();data=summarize(args.root.resolve())
    if args.export:export(data,args.root.resolve())
    print(json.dumps(data,ensure_ascii=False,indent=2))
