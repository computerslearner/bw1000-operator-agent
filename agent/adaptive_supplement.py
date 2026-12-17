"""One requested same-target F/final recheck. No model calls or additional points."""
import argparse
from pathlib import Path
import time

from agent.generation import read
from agent.source_scoring import bound
from agent.matrix_sweep import frozen,freeze
from runner.device import verify_assigned_device

if __package__:
    from . import adaptive_development as engine,adaptive_scope as scope
    from .cooperative_cost import Ledger
else:
    import adaptive_development as engine,adaptive_scope as scope
    from cooperative_cost import Ledger


def run(root):
    plan=read(root/'plan.json');row=next(r for r in plan['cases'] if r['task']=='matmul_v1')
    folder=root/'matmul_v1';final=read(folder/'result.json');identities=read(folder/'identities.json')
    if (folder/'idle-F-recheck.json').exists():return
    t,entry=frozen(bound(plan['release']),'matmul_v1');t.out=folder;t.target=row['shape']
    t.pci=verify_assigned_device()['pci_bus_id'];t.g0=row['g0'];t.parent=t.store.load(t.g0)
    t.base=read(bound(identities['reports']['G0']));t.state['spec']['baseline']=identities['reports']['G0']
    t.state['candidates']={cid:dict(evaluation=ref) for cid,ref in
      ((row['g0'],identities['reports']['G0']),(entry['final'],identities['reports']['F']),
       (final['selected'],final['evaluation']))}
    t.state['started']=time.time();t.state['spec']['limits']['wall']=900
    ledger=Ledger(root/'cost.jsonl');ledger.context=dict(task=t.task,shape=t.target)
    with scope.ScopedContainers(t.task,t.target),ledger.instrument():
        result=engine.independent(t,folder/'idle-F-recheck',entry['final'],final['selected'],ledger)
    freeze(folder/'idle-F-recheck.json',result)
    print('F/final recheck',result['decision']['shapes'][t.target],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    run(cli.parse_args().root.resolve())
