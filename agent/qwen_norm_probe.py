"""Measure one registered BF16 hypothesis on its bound Qwen activation and PCI device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from optimization.jobs import device_slot
from optimization.mechanism_trial import freeze
from runner.contract import ROOT
from runner.device_pool import binding_environment, choose, scan
from runner.observation import digest
from runner.process import save

STUDIES = ROOT / "results/engineering/operator_skills"
PARENT = STUDIES / "release01"
KERNELS = STUDIES / "depth08"


def read(path):
    return json.loads(Path(path).read_bytes())


def source_inputs(profile_path, action):
    profile = read(profile_path)
    ref = profile["sample"]
    sample = (profile_path.parent / ref["path"]).resolve()
    if not sample.is_relative_to(profile_path.parent.resolve()) or digest(sample) != ref["sha256"]:
        raise ValueError("activation differs from the profile receipt")
    if profile["source"] != digest(PARENT / "norm.hip"):
        raise ValueError("profile uses a different inverse/scale source")
    parent = read(PARENT / "protocol.json")
    if digest(PARENT / "norm.so") != parent["binary"] or parent["source"] != profile["source"]:
        raise ValueError("parent binary or source changed")
    if action not in ("fuse", "rows2", "rows4", "rows8"):
        raise ValueError("unknown benchmark action")
    if action == "fuse" and profile["shape"] == [1, 3584]:
        source = ROOT / "kernels/hcu/qwen_decode_rmsnorm.hip"
        expected = read(STUDIES / "depth10/long_exact/protocol.json")["source"]
    else:
        source = KERNELS / ("fused.hip" if action == "fuse" else "grouped.hip")
        expected = read(KERNELS / "release.json")["files"][str(source.relative_to(ROOT))]
    if digest(source) != expected:
        raise ValueError("registered candidate source changed")
    return profile, sample, parent, source


def worker(profile_path, action, directory):
    import ctypes as C
    import os
    import torch
    from optimization.qwen_norm_dispatch import FusedQwenNorm
    from optimization.qwen_norm_fragment import QwenNormFragment
    from runner.device import verify_assigned_device

    sys.path.insert(0, str(STUDIES/"depth01"))
    from trial import calibrated

    profile, sample, parent_info, source = source_inputs(profile_path, action)
    pci = verify_assigned_device()["pci_bus_id"]
    if pci != profile["pci"]:
        raise ValueError("scoring card differs from the profile")
    torch.set_num_threads(1)
    lib = directory/"candidate.so"
    flags = parent_info["compiler"][:7]
    if action != "fuse":
        flags.append("-DROWS=" + action[4:])
    cmd = [*flags,str(source),"-o",str(lib)]
    subprocess.run(cmd,check=True)
    parent = QwenNormFragment(PARENT/"norm.so")
    with torch.inference_mode():
        item = torch.load(sample, map_location="cpu", weights_only=True)
        x,g,want = (item[k].cuda() for k in ("x","gamma","expected"))
        m,n = profile["shape"]
        if (x.shape != (1,m,n) or g.shape != (n,) or n != 3584 or want.shape != x.shape
                or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (x,g,want))):
            raise ValueError("profile and activation contract differ")
        ref = lambda:parent(x,g,1e-6,"both")
        if action == "fuse":
            symbol = "qwen_decode_ordered_launch" if m == 1 else "fused_launch"
            fn = FusedQwenNorm(lib, symbol).forward(None,g,{m})
            candidate = lambda:fn(x)
        else:
            child = QwenNormFragment(PARENT/"norm.so")
            binary = C.CDLL(str(lib))
            child.inv = binary.inv_launch
            child.inv.argtypes = parent.inv.argtypes
            candidate = lambda:child(x,g,1e-6,"both")
        initial_x,initial_g = x.clone(),g.clone()
        tol = parent_info["plan"]["tolerance"]
        correct = all(torch.allclose(fn().float(),want.float(),**tol) for fn in (ref,candidate))
        if action == "fuse" and m == 1:
            correct = correct and torch.equal(candidate().view(torch.uint8), want.view(torch.uint8))
        correct = correct and torch.equal(initial_x,x) and torch.equal(initial_g,g)
        timing = calibrated(ref,candidate) if correct else None
    save(directory/"result.json",dict(pid=os.getpid(),pci=pci,correct=correct,timing=timing,
         source=digest(source),binary=digest(lib),sample=digest(sample),compiler=cmd))


def probe(profile_path, action, out):
    profile_path = Path(profile_path).resolve()
    profile,sample,parent,source = source_inputs(profile_path, action)
    out = Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    mapping = read(ROOT/"env/device_mapping.json")["devices"]
    pci = profile["pci"]
    device = next(row for row in mapping if row["pci_bus_id"] == pci)
    freeze(out/"protocol.json",dict(action=action,profile=digest(profile_path),sample=digest(sample),pci=pci,
           source=digest(source),parent=parent["binary"],confirmations=3))
    phases = []
    for index in range(3):
        directory = out/f"phase{index}"
        directory.mkdir(exist_ok=True)
        with device_slot(ROOT/"results/source_optimization"/(".card-"+pci.replace(":","_")+".lock"),wait_seconds=900):
            if not (directory/"result.json").is_file():
                rows=scan(mapping)
                save(directory/"admission.json",rows)
                selected=choose([r if r["pci_bus_id"]==pci else {**r,"samples":[]} for r in rows],
                                min_free_bytes=4*2**30,max_busy=10)
                subprocess.run([sys.executable,"-m","agent.qwen_norm_probe",str(profile_path),action,str(directory)],
                               check=True,env=binding_environment(selected))
            report=read(directory/"result.json")
            if report["source"]!=digest(source) or report["sample"]!=digest(sample) or report["pci"]!=pci:
                raise ValueError("probe receipt differs from frozen inputs")
            phases.append(report)
    if len({p["pid"] for p in phases})!=3:
        raise RuntimeError("expected three independent measurements")
    passed=all(p["correct"] and p["timing"]["passed"] for p in phases)
    result=dict(action=action,criterion="three independent calibrated complete module calls",confirmed_fragment=passed,
                speedups=[p["timing"]["pair"]["speedup"] if p["timing"] else None for p in phases])
    freeze(out/"result.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile",type=Path)
    parser.add_argument("action",choices=["fuse","rows2","rows4","rows8"])
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    worker(args.profile,args.action,args.directory)
