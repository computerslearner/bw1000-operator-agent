"""Reproduce one frozen source and input panel in three independent HCU processes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from runner.contract import ROOT
from runner.process import save


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(path, record):
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError(f"frozen inputs differ: {path}")
    else:
        save(path, record)


def run_phases(script, source, plan, phase):
    from optimization.jobs import device_slot
    from runner.device import verify_assigned_device
    from runner.device_pool import scan, choose
    from runner.workload_measure import normal_pair
    from runner.workload_protocol import noise_gate
    import torch

    root = script.parent
    device = json.loads((root / 'device.json').read_bytes())
    pci = device['pci']
    binary = source.with_suffix('.so')
    if len(sys.argv) == 1:
        cmd = ['/opt/dtk/bin/hipcc', '-O3', '-std=c++17', '-ffp-contract=off', '-shared', '-fPIC',
               '--offload-arch=gfx936', str(source), '-o', str(binary)]
        if not (root/'protocol.json').exists():
            subprocess.run(cmd, check=True)
        freeze(root/'protocol.json', dict(plan=plan, compiler=cmd, pci=pci, torch=torch.__version__,
               hip=torch.version.hip, launcher=checksum(script), source=checksum(source), binary=checksum(binary),
               harness=checksum(__file__), timing=checksum(ROOT/'runner/workload_measure.py'),
               gate='2 A/A pairs, symmetric drift, max(3%, 3*drift), IQR<=10%, up to 2 AA windows',
               cpu=sorted(os.sched_getaffinity(0))))
        for index in range(3):
            if not (root/f'phase{index}.json').exists():
                subprocess.run([sys.executable, str(script), str(index)], check=True)
        return
    index = int(sys.argv[1])
    assert verify_assigned_device()['pci_bus_id'] == pci
    contract = json.loads((root/'protocol.json').read_bytes())
    assert [contract[k] for k in ('source','binary','launcher','harness')] == [checksum(p) for p in (source,binary,script,__file__)]
    with device_slot(ROOT/'results/source_optimization'/('.card-'+pci.replace(':','_')+'.lock'), wait_seconds=900):
        import time
        for attempt in range(180):
            rows = scan(device['mapping'])
            save(root/f'admit-{index}-{attempt}.json', rows)
            try:
                choose([r if r['pci_bus_id']==pci else {**r,'samples':[]} for r in rows], min_free_bytes=4*2**30,max_busy=10)
                break
            except RuntimeError:
                time.sleep(3)
        else:
            raise RuntimeError('bound device remains busy')
        def measure(a,b):
            windows=[]
            for _ in range(2):
                controls=[normal_pair(a,a) for _ in range(2)]
                gate=noise_gate(controls)
                drift=max(max(p['speedup'],1/p['speedup'])-1 for p in controls)
                gate['minimum_gain']=max(.03,3*drift)
                windows.append(dict(controls=controls,gate=gate))
                if gate['passed']:break
            pair=normal_pair(a,b)
            return dict(windows=windows,pair=pair,passed=bool(gate['passed'] and pair['stable']
                        and pair['speedup']>=1+gate['minimum_gain']))
        with torch.inference_mode():
            data=phase(plan,index,measure)
        save(root/f'phase{index}.json',dict(index=index,pci=pci,**data))
        print('completed phase',index,flush=True)
