"""Verify the last bounded raw check and report local retention without time claims."""
import argparse
import csv
import json
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound, receipt
from analysis.body_results import compare


def summary(root):
    spec=read(root/'protocol.json')
    for ref in spec['code']+[spec['model'],spec['release'],spec['config'],spec['replay']]: bound(ref)
    config=read(bound(spec['config']));release=read(bound(spec['release']))
    out=dict(mode='B-only',pci=spec['device']['pci_bus_id'],time_criterion='unjudgeable',cases=[])
    total_calls=0
    for task,shape in config['cases']:
        folder=root/task
        row=dict(task=task,shape=shape,status='running',calls=0,input_tokens=0,output_tokens=0,request_seconds=0.,turns=[])
        out['cases'].append(row)
        if not (folder/'bindings.json').exists(): continue
        binding=read(folder/'bindings.json');base=read(bound(binding['baseline']));F=read(bound(binding['frozen']))
        if (base['device']!=spec['device'] or F['device']!=spec['device']
                or base['source_candidate_id']!=binding['g0'] or F['source_candidate_id']!=binding['F']
                or release['tasks'][task]['final']!=binding['F']
                or any(r['status']!='provisional_pass' for r in (base,F))):
            raise ValueError('baseline/F binding changed')
        def sample(report):
            s,=[r for r in report['timing']['shapes'] if r['shape_id']==shape]
            return dict(us=s['candidate']['wall_group_mean_us']['median_us'],
                        torch_us=s['reference']['wall_group_mean_us']['median_us'],vs_torch=s['wall_speedup'])
        row.update(G0=sample(base),F=sample(F),g0=binding['g0'],frozen=binding['F'])
        for statepath in sorted(folder.glob('*/request-state.json')):
            s=read(statepath);req=read(statepath.with_name('request.json'))
            for k in ('request','response'):
                if k+'_sha256' in s and receipt(statepath.with_name(k+'.json'))['sha256']!=s[k+'_sha256']:
                    raise ValueError('request/response changed')
            payload=json.loads(req['messages'][1]['content'])
            if (payload['g0']!=Path(base['source_path']).read_text() or payload['target']!=shape
                    or set(payload['launch'])!={'calls','workspace_count'}
                    or any(set(c)!={'grid','block','shared'} for c in payload['launch']['calls'])):
                raise ValueError('raw source or whitelist drift')
            row['calls']+=1
            row['input_tokens']+=s.get('usage',{}).get('prompt_tokens',0)
            row['output_tokens']+=s.get('usage',{}).get('completion_tokens',0)
            row['request_seconds']+=s.get('seconds',0)
        if row['calls']>2: raise ValueError('shape call budget exceeded')
        total_calls+=row['calls']
        for f in sorted(folder.glob('*/turn.json')):
            turn=read(f);item={k:turn[k] for k in ('phase','hypothesis','error','metrics','iqr') if k in turn}
            if turn['phase']=='timed':
                report=read(bound(turn['evaluation']));pair=read(bound(turn['pair']))
                if (report['status']!='provisional_pass' or report['device']!=spec['device']
                        or report['source_candidate_id']!=turn['candidate']
                        or [p['source_candidate_id'] for p in pair['input_reports']]!=[binding['g0'],turn['candidate']]):
                    raise ValueError('invalid correct candidate')
                item.update(candidate=turn['candidate'],score=sample(report))
            row['turns'].append(item)
        if (folder/'result.json').exists():
            result=read(folder/'result.json')
            if result['g0']!=binding['g0'] or result['F']!=binding['F']:raise ValueError('wrong final choice')
            row.update(status='complete',selected=result['selected'],retained=result['retained'],
                       optimization_seconds=result['optimization_seconds'],external_f_seconds=result['external_f_seconds'],
                       evidence=str((folder/'result.json').resolve()))
            if 'screen' in result:
                row['vs_F_screen']=result['screen']['summary']['shapes'][shape]
            if result['retained']:
                verdict=compare(result['independent'],binding['F'],result['selected'],shape,out['pci'])
                if verdict['status']!='gain':raise ValueError('unconfirmed retention')
                row['independent']=verdict
    if total_calls>6:raise ValueError('batch call budget exceeded')
    out['calls']=total_calls
    return out


def export(result, file):
    fields=('task','shape','evidence','g0','frozen','selected','G0_us','F_us','candidate_us',
            'candidate_torch_us','vs_G0','vs_F_screen','independent_speedups','independent_iqrs','retained',
            'calls','input_tokens','output_tokens','request_seconds','optimization_seconds','external_f_seconds',
            'time_criterion','phases')
    with file.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in result['cases']:
            item={k:row[k] for k in fields if k in row}
            item.update(G0_us=row.get('G0',{}).get('us'),F_us=row.get('F',{}).get('us'),
                        time_criterion=result['time_criterion'],phases='|'.join(t['phase'] for t in row['turns']))
            valid=[t for t in row['turns'] if t['phase']=='timed']
            if valid:
                t=max(valid,key=lambda t:t['metrics']['wall_vs_g0'])
                item.update(candidate_us=t['score']['us'],candidate_torch_us=t['score']['torch_us'],
                            vs_G0=t['metrics']['wall_vs_g0'])
            item['vs_F_screen']=row.get('vs_F_screen',{}).get('speedup')
            if 'independent' in row:
                item.update(independent_speedups=json.dumps(row['independent']['speedups']),
                            independent_iqrs=json.dumps(row['independent']['relative_iqrs']))
            writer.writerow(item)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('--csv',type=Path)
    args=cli.parse_args();result=summary(args.root.resolve())
    if args.csv:export(result,args.csv.resolve())
    print(json.dumps(result,ensure_ascii=False,indent=2))
