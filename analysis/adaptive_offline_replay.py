"""Replay this batch's original MatMul responses without model calls or device work."""
import argparse
import json
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound, receipt
from agent.matrix_sweep import freeze

if __package__:
    from agent.adaptive_offline_edits import context, replay
else:
    from adaptive_offline_edits import context, replay


def run(root):
    folder=root/'matmul_v1';ids=read(folder/'identities.json')
    score=read(bound(ids['reports']['G0']));source=Path(score['source_path'])
    raw=source.read_text();sha=score['source_hash']
    if score['status']!='provisional_pass' or score['source_candidate_id']!=read(root/'plan.json')['cases'][0]['g0']:
        raise ValueError('not the validated real G0')
    out=root/'offline-edits';out.mkdir(exist_ok=True);rows=[]
    for n in (1,2):
        work=folder/str(n);state=read(work/'request-state.json')
        for kind in ('request','response'):
            if receipt(work/(kind+'.json'))['sha256']!=state[kind+'_sha256']:
                raise ValueError('changed original response')
        packet=json.loads(read(work/'request.json')['messages'][1]['content'])
        ctx=context(raw,'matmul_v1','L01',[512]*3,sha)
        if packet['editable_body']!=ctx['editable_body']:
            raise ValueError('original parent body changed')
        original=read(work/'turn.json')
        value=dict(round=n,original_turn=receipt(work/'turn.json'),request=receipt(work/'request.json'),
                   response=receipt(work/'response.json'),original_error=original.get('error'))
        try:
            result=replay(raw,'matmul_v1','L01',[512]*3,original,sha)
            target=out/f'matmul-round{n}.py';target.write_text(result['source'])
            value.update(status='offline_accepted',rendered_source=receipt(target),
                         edited_host_tiles=result['edited_host_tiles'],target_only=result['target_only'])
        except (ValueError,SyntaxError) as error:
            value.update(status='offline_rejected',reason=str(error))
        rows.append(value)
    if rows[0]['status']!='offline_accepted' or rows[1]['status']!='offline_rejected' or 'Wave64' not in rows[1]['reason']:
        raise ValueError('real-response regression expectation failed')
    freeze(out/'replay.json',dict(parent_source=receipt(source),parent_evaluation=ids['reports']['G0'],
           explicit_regions=ctx,rows=rows,code=receipt(Path(__file__)),new_requests=0,compilations=0,
           device_runs=0,performance_evidence=False,active_controller_changed=False))
    print(json.dumps(rows,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    run(cli.parse_args().root.resolve())
