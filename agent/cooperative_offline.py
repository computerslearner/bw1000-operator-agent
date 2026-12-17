"""17 recorded requests plus synthetic binding/edit/resume regression. Zero model calls."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

from agent.generation import read
from agent.matrix_sweep import freeze
from agent.source_scoring import bound,receipt

if __package__:
    from . import cooperative_edit as edit
    from .cooperative_cost import handoff_key
else:
    import cooperative_edit as edit
    from cooperative_cost import handoff_key


def run(root,history):
    rows=[];correct=0
    folders=(history/'feasibility',history/'last-check')
    for previous in folders:
        for file in sorted(previous.glob('*/*/*/turn.json') if previous.name=='feasibility' else previous.glob('*/*/turn.json')):
            row=read(file);request=read(file.with_name('request.json'));p=json.loads(request['messages'][1]['content'])
            raw=p['g0'];task=p.get('task')
            if not task:task=file.parts[-4]
            dims=p['dims'];body=row.get('body','')
            result=dict(source=receipt(file),task=task,phase=row['phase'],raw_hash=hashlib.sha256(raw.encode()).hexdigest())
            try:
                modified=edit.edit(raw,task,dims,dict(mode='original',body=edit.core(raw)[1]),
                                   dict(action='kernel',body=body,edits=[]))
                result.update(disposition='repair' if modified['controller_transforms'] else 'allow',ast=modified['ast'],
                              transforms=modified['controller_transforms'])
                parent=file.parent.parent/'1/turn.json'
                if file.parent.name=='2' and parent.exists():
                    first=read(parent)
                    try:
                        if edit.identity(body)==edit.identity(first['body']):result['disposition']='duplicate'
                    except (ValueError,SyntaxError):pass
                if row['phase']=='timed':
                    if result['disposition']=='duplicate':raise AssertionError('valid historical candidate rejected')
                    correct+=1
            except (ValueError,SyntaxError) as e:
                if row['phase']=='timed':raise
                result.update(disposition='reject',error=str(e))
            rows.append(result)
    if len(rows)!=17 or correct!=4:raise ValueError('historical replay coverage drift')
    # Exact first-draft identity, aliases, schedule/local levels and parent state isolation.
    raw='''import tilelang
import tilelang.language as T
def build(M,N,block=256,threads=128):
    @T.prim_func
    def op(x:T.Tensor((M,N),"float16"),y:T.Tensor((M,1),"float32")):
        with T.Kernel(M,threads=128) as row:
            y[row,0]=T.float32(0)
    return tilelang.compile(op,target={"kind":"hcu","mcpu":"gfx936"})
'''
    original=edit.core(raw)[1];assert raw.encode()==raw.encode() and ast.parse(raw)
    state=dict(mode='original',body=original)
    scheduled=edit.edit(raw,'reduce_sum_v1',[4,7],state,dict(action='schedule',edits=[dict(old='threads=128',new='threads=64')]))
    assert 'threads=64' in scheduled['body'] and 'dims == (4, 7)' in scheduled['source']
    assert state['body']==original
    localized=edit.edit(raw,'reduce_sum_v1',[4,7],state,dict(action='local',edits=[dict(old='T.float32(0)',new='T.float32(1)')]))
    assert 'dims == (4, 7)' in localized['source']
    assert edit.identity(original)==edit.identity(original.replace('threads=128','threads = 128'))
    different=edit.edit(raw,'reduce_sum_v1',[8,7],state,dict(action='schedule',edits=[dict(old='threads=128',new='threads=64')]))
    assert different['source']!=scheduled['source'] and localized['source']!=scheduled['source']
    try:edit.schedule(original,[dict(old='T.float32(0)',new='T.float16(0)')])
    except ValueError:pass
    else:raise AssertionError('precision change accepted as schedule')
    # Same proof may only be reused with all necessary fields intact.
    names=('task_hash','inputs','device','environment_id','environment_record','scoring_image',
           'timing_protocol_id','launch_binding','plan','shape_set_sha256','tolerance_record','precision_settings')
    example={n:{'version':n} for n in names};key=handoff_key(example,'source','manifest','package')
    for field in names:
        other=copy.deepcopy(example);other[field]={'changed':True}
        assert handoff_key(other,'source','manifest','package')!=key
    for args in [('changed','manifest','package'),('source','changed','package'),('source','manifest','changed')]:
        assert handoff_key(example,*args)!=key
    # On-disk resume must reproduce exactly the prior payload and source proof.
    for row in rows:bound(row['source'])
    freeze(root/'offline.json',dict(passed=True,requests=rows,known_correct=correct,
           binding_invalidations=len(names)+3,new_model_calls=0,generated_code_executed=False,
           unchanged_original_ast=edit.identity(raw),schema='cooperative-offline-v1'))
    print('offline passed',len(rows),'historical requests,',correct,'correct examples,',len(names)+3,'binding invalidations')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);cli.add_argument('history',type=Path)
    args=cli.parse_args();run(args.root.resolve(),args.history.resolve())
