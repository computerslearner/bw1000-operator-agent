"""Six historical response regressions and all legal transforms, no device/model work."""
import argparse
import ast
import json
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import freeze as record
from agent.source_scoring import bound,receipt
def cost_files(files):
    total=dict(calls=0,input_tokens=0,output_tokens=0,thinking_tokens=0,request_seconds=0.)
    for path in files:
        state=read(path);usage=state.get('usage',{})
        total['calls']+=1;total['input_tokens']+=usage.get('prompt_tokens',0)
        total['output_tokens']+=usage.get('completion_tokens',0)
        total['thinking_tokens']+=usage.get('reasoning_tokens',usage.get('completion_tokens_details',{}).get('reasoning_tokens',0))
        total['request_seconds']+=state.get('seconds',0.)
    return total

if __package__:
    from . import adaptive_decisions as d
else:
    import adaptive_decisions as d


def run(root):
    plan=read(root/'plan.json');origin=bound(plan['origin']).parent
    rows=[];options_total=0;old_states=[]
    for spec in plan['cases']:
        task,shape,dims=spec['task'],spec['shape'],spec['dims'];folder=origin/task
        ids=read(folder/'identities.json');score=read(bound(ids['reports']['G0']))
        raw=Path(score['source_path']).read_text();sha=score['source_hash']
        prior=read(folder/'1/turn.json');facts=prior['hardware']
        if task=='matmul_v1':
            if facts['static_mmac']['status']!='present':raise ValueError('real parent MMAC unavailable')
        options=d.options(task,shape,dims,facts)
        if len(options)<2:raise ValueError('no meaningful joint choice')
        for key,value in options.items():
            wire=dict(choice=key,hypothesis='offline legal mapping')
            p=d.wire_consume(task,json.loads(json.dumps(wire)),options)
            mutation=d.render(raw,task,shape,dims,p,facts,sha)
            ast.parse(mutation['source']);options_total+=1
            # The unchanged G0 is the fallback implementation in every generated module.
            old=ast.parse(raw);new=ast.parse(mutation['source'])
            fn=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name=='_adaptive2_fallback');fn.name='build'
            original=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name=='build')
            if ast.dump(fn)!=ast.dump(original):raise ValueError('non-target fallback drift')
        for number in (1,2):
            work=folder/str(number);old=read(work/'turn.json');state=read(work/'request-state.json')
            old_states.append(work/'request-state.json')
            for kind in ('request','response'):
                if receipt(work/(kind+'.json'))['sha256']!=state[kind+'_sha256']:raise ValueError('old request changed')
            packet=json.loads(read(work/'request.json')['messages'][1]['content'])
            if packet['parent_id']!=spec['g0'] or packet['dims']!=dims:raise ValueError('historical parent mismatch')
            row=dict(task=task,shape=shape,round=number,legacy=receipt(work/'turn.json'),
                     request=receipt(work/'request.json'),response=receipt(work/'response.json'),old_phase=old['phase'])
            p=None
            if task=='matmul_v1' and number==1:
                if old['edits']!=[dict(old='block_m = 16\nblock_n = 16',new='block_m = 32\nblock_n = 32')]:raise ValueError('history tile changed')
                p=dict(strategy='mmac_tiled',parameters=dict(bm=32,bn=32,bk=16,threads=128,stages=1),hypothesis=old['hypothesis'])
                row['regression']='historical tile proposal now expressible through validated host edits'
            elif task=='matmul_v1':
                bad=dict(strategy='mmac_tiled',parameters=dict(bm=16,bn=16,bk=16,threads=16,stages=1),hypothesis='old16')
                try:d.validate(task,shape,dims,bad,facts)
                except ValueError:row['regression']='16 threads cannot enter the Wave64 joint menu; inherited bridge remains controller-owned'
                else:raise ValueError('illegal wave admitted')
            elif task=='layernorm_compat_v1' and number==1:
                p=dict(strategy='chunk_reload',parameters=dict(tile=256,threads=256),hypothesis='old legal launch change')
                row['regression']='legal launch change expressible with explicit host tile and launch'
            elif task=='layernorm_compat_v1':
                bad=dict(strategy='row_cache',parameters=dict(tile=256,threads=128),hypothesis='incomplete cache')
                try:d.validate(task,shape,dims,bad,facts)
                except ValueError:row['regression']='partial final-tile cache cannot enter full-row-cache menu'
                else:raise ValueError('partial row cache admitted')
            elif number==1:
                p=dict(strategy='rows_parallel',parameters=dict(rows=2,tile=256,threads=128),hypothesis='complete analogue of historical row grouping intent')
                row['regression']='partial legacy rename is not consumed; deterministic analogue includes row ownership, loads, reduction and unique stores'
            else:
                bad=dict(strategy='serial_row',parameters=dict(rows=1,tile=256,threads=128),hypothesis='old serial row')
                try:d.consume(task,bad)
                except ValueError:row['regression']='whole-row serial strategy unavailable'
                else:raise ValueError('serial strategy admitted')
            if p:
                mutation=d.render(raw,task,shape,dims,p,facts,sha)
                row.update(analogue_source_sha256=mutation['source_sha256'],decision=p,
                           controller_transform=mutation['controller_transform'])
            row['legal_joint_choices']=len(options);rows.append(row)
    if len(rows)!=6:raise ValueError('expected all six historical responses')
    record(root/'offline.json',dict(passed=True,historical_rows=rows,legal_transforms_syntax_checked=options_total,
        schema='legal choice ID only; exact consumer roundtrip',old_adaptive01_actual_costs=cost_files(old_states),
        new_requests=0,compilations=0,device_runs=0,performance_claim=False,
        toolchain_partition_note='installed HCU layout supports n_recompute; menu conservatively excludes fewer output microtiles than waves, not universally illegal',
        code=receipt(Path(__file__))))
    print('offline passed:',len(rows),'historical rows;',options_total,'legal source transforms',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    run(cli.parse_args().root.resolve())
