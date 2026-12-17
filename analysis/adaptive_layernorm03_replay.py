"""Offline replay of the two consumed LayerNorm L02 candidates; no device/model work."""
import argparse
import hashlib
import json
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound,receipt
try:
    from agent.adaptive_policy import graph_key
except ImportError:
    from adaptive_policy import graph_key
from optimization.device_worker import CACHE


def run(root):
    folder=root/'layernorm_compat_v1';rows=[];total=dict(calls=0,input_tokens=0,output_tokens=0,thinking_tokens=0,seconds=0.)
    for n in (1,2):
        work=folder/str(n);turn=read(work/'turn.json');state=read(work/'request-state.json');request=read(work/'request.json')
        usage=state['usage'];total['calls']+=1;total['input_tokens']+=usage.get('prompt_tokens',0);total['output_tokens']+=usage.get('completion_tokens',0);total['thinking_tokens']+=usage.get('reasoning_tokens',0);total['seconds']+=state.get('seconds',0.)
        report=read(bound(turn['evaluation']));cid=turn['candidate'];pkg_path=None
        for f in CACHE.glob('*/'+cid+'.json'):
            if receipt(f)['sha256']==report['device_packages'][cid]:pkg_path=f;break
        if pkg_path is None:raise ValueError('candidate package evidence missing')
        package=read(pkg_path);case=package['cases']['2048x4096'];graph=case['graph'];fingerprint=graph_key(graph)
        if isinstance(graph,dict) and set(graph)=={'tile','threads'}:raise ValueError('parameter dict masquerading as graph')
        rows.append(dict(round=n,request=receipt(work/'request.json'),response=receipt(work/'response.json'),turn=receipt(work/'turn.json'),
            candidate=cid,source_hash=turn['mutation']['source_sha256'],evaluation=turn['evaluation'],evaluation_status=report['status'],
            timing_scope=report['timing_scope'],candidate_median_us=report['timing']['shapes'][0]['candidate']['wall_group_mean_us']['median_us'],
            graph_fingerprint=fingerprint,graph=graph,hardware=json.loads(request['messages'][1]['content'])['hardware'],
            controller_error=turn.get('error')))
    result=dict(status='replay_blocked',reason='no target pair report was persisted; no new pair/retry allowed',rows=rows,cost=total,
        no_device_runs=True,no_model_requests=0,performance_decision='unknown',source_evidence_unchanged=True)
    (root/'layernorm-l02-replay.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path);run(cli.parse_args().root.resolve())
