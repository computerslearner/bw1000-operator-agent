"""Adaptive-04 independent pairs for existing adaptive-03 candidates only."""
import argparse
import json
import time
from pathlib import Path


def graph_identity(package, shape_key):
    """Return a complete graph and its fingerprint; hashes/parameters are never graphs."""
    try:
        from agent.adaptive_policy import graph_key
    except ImportError:
        from adaptive_policy import graph_key
    graph=package['cases'][shape_key]['graph']
    if not isinstance(graph,dict) or set(graph)!={'binaries','calls','workspace'}:
        raise ValueError('candidate package does not contain a complete device graph')
    return dict(graph=graph,graph_fingerprint=graph_key(graph))


def _load(path):
    from agent.generation import read
    return read(path)


def _pair_target(source_root,out,task,shape,ids):
    from agent.generation import read
    from agent.matrix_sweep import frozen,source
    from agent.source_scoring import bound,receipt
    try:
        from agent.adaptive_development import paired,package
    except ImportError:
        from adaptive_development import paired,package
    try:
        from agent.cooperative_cost import Ledger
    except ImportError:
        from cooperative_cost import Ledger
    try:
        from agent import adaptive_scope as scope
    except ImportError:
        import adaptive_scope as scope
    from runner.device import verify_assigned_device
    plan=read(source_root/'plan.json');cfg=read(bound(plan['config']))
    result_name='layernorm-l02-result.json' if task=='layernorm_compat_v1' else 'matmul-l02-result.json'
    result=read(source_root/result_name);g0=read(source_root/'g0-final.json' if task=='layernorm_compat_v1' else source_root/'matmul-g0-final.json')
    device=verify_assigned_device()
    if device['pci_bus_id']!='0000:86:00.0' or g0['device']!=device:raise ValueError('adaptive-04 pair device changed')
    t,entry=frozen(bound(plan['release']),task);t.target=shape;t.out=out/task;t.pci=device['pci_bus_id'];t.g0=g0['source_candidate_id'];t.parent=t.store.load(t.g0);t.base=read(bound(g0['evaluation']))
    t.out.mkdir(parents=True,exist_ok=True);(t.out/'admissions').mkdir(parents=True,exist_ok=True)
    t.state['started']=time.time();t.state['spec']['limits']['wall']=cfg.get('max_seconds_per_shape',2700);t.state['spec']['baseline']=g0['evaluation'];t.state['spec']['cpu_affinity']=[16]
    t.state['candidates']={t.g0:dict(evaluation=g0['evaluation'])}
    history=result['history'];rows=[];ledger=Ledger(out/'cost.jsonl');ledger.context=dict(task=task,shape=shape)
    pairs_dir=t.out/'pairs';pairs_dir.mkdir(parents=True,exist_ok=True)
    for index,cid in enumerate(ids,1):
        h=next(item for item in history if item.get('candidate')==cid)
        evaluation=h['evaluation'];t.state['candidates'][cid]=dict(evaluation=evaluation)
        report=read(bound(evaluation));pkg,graphs=package(t,cid,report);identity=graph_identity(read(pkg),'2048x4096' if task=='layernorm_compat_v1' else '1024x1024x1024')
        row=dict(task=task,shape=shape,round=h['round'],candidate=cid,parent=t.g0,
                 source_hash=h.get('mutation',{}).get('source_sha256'),candidate_report=receipt(bound(evaluation)),
                 device_package_sha256=report['device_packages'][cid],graph_fingerprint=identity['graph_fingerprint'],
                 device=device,correctness_status=report['status'],timing_scope=report.get('timing_scope'))
        work=pairs_dir/str(index)
        try:
            with scope.ScopedContainers(task,shape),ledger.instrument():
                trial=paired(t,work,'adaptive04-independent',t.g0,cid,ledger)
            v=trial['summary']['shapes'][shape];row.update(pair=trial,independent_speedup=v['speedup'],relative_iqr=max(v[k]['relative_iqr'] for k in ('reference','candidate')),status='paired')
            row['qualifies']=v['speedup']>=1.03 and row['relative_iqr']<=.1
        except Exception as error:
            row.update(status='replay_blocked',error=type(error).__name__+': '+str(error)[:500],qualifies=False)
        rows.append(row)
    return dict(task=task,shape=shape,device=device,rows=rows,cost_path=str(out/'cost.jsonl'))


def run(source_root,out):
    source_root=Path(source_root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    result=dict(kind='adaptive-04 existing-candidate independent replay',model_requests=0,production_changed=False)
    result['layernorm']=_pair_target(source_root,out,'layernorm_compat_v1','L02',[
        '3b4ebdb1684aa3842cd86cf4944a8566d9d2d00cfdf30149194c9cc182707b0f',
        'bee532493110c6dd73962fd3e489d5ac5b1ebc1105193d6945e984c20d1daa9e'])
    result['matmul']=_pair_target(source_root,out,'matmul_v1','L02',[
        '40a76b8a68f2f86b36ad127d2928a0f96c6b3760aecfb11a7bc3842bc91fb38e',
        '40a76b8a68f2f86b36ad127d2928a0f96c6b3760aecfb11a7bc3842bc91fb38e'])
    (out/'adaptive04-replay-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('source_root',type=Path);cli.add_argument('out',type=Path);a=cli.parse_args();run(a.source_root,a.out)
