"""Complete independent F measurements even when a generated arm is missing. No model calls."""
import argparse
import time
from pathlib import Path

from agent.body_acceptance import start
from agent.generation import read
from agent.matrix_sweep import freeze,frozen
from agent.source_scoring import bound,receipt
from runner.device import verify_assigned_device


def run(root):
    plan=read(root/'plan.json');cfg=read(bound(plan['config']));device=verify_assigned_device()
    if device!=read(root/'device.json'):raise ValueError('wrong comparison card')
    for case in plan['cases']:
        folder=root/case['task']/'external-F';(folder/'admissions').mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():continue
        # Reuse only the already-bound research F report, otherwise measure this immutable F.
        comparison=root/case['task']/'comparison'
        found=None
        for f in (comparison/'recovered-result.json',comparison/'result.json'):
            if f.exists() and read(f).get('F_evaluation'):found=read(f);break
        if found:
            report=read(bound(found['F_evaluation']))
            if report['device']!=device:raise ValueError('F report PCI drift')
            freeze(folder/'result.json',dict(candidate=found['F'],evaluation=found['F_evaluation'],reused=True,seconds=0.))
            continue
        clock=time.monotonic();t,entry=frozen(bound(plan['F']),case['task'])
        t.out=folder;t.pci=device['pci_bus_id'];t.g0=entry['final'];t.parent=t.store.load(t.g0)
        t.state['started']=time.time();t.state['spec']['limits']['wall']=900
        start(t,device,folder/'reference')
        from optimization.device_worker import CACHE
        from agent.schedule_search import fingerprints
        report=t.base
        package,=[p for p in CACHE.glob('*/'+t.g0+'.json') if receipt(p)['sha256']==report['device_packages'][t.g0]]
        if fingerprints(read(package)['cases'],t.dims)!=entry['expected']:raise ValueError('F graph drift')
        freeze(folder/'result.json',dict(candidate=t.g0,evaluation=t.state['candidates'][t.g0]['evaluation'],
               package=receipt(package),reused=False,seconds=time.monotonic()-clock))
        print(case['task'],'external F verified',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('root',type=Path)
    run(cli.parse_args().root.resolve())
