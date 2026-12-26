"""Device-only development worker for previously unseen matrix geometries."""
import hashlib
import importlib
import json
from pathlib import Path

import torch
from runner.device import verify_assigned_device
from runner.device_package import LaunchGraph, prepare_launch, prepared_launch_binding
from runner.observation import digest
from runner.process import save
from runner.timing import benchmark_weekly_pair
from runner.weekly import inspect_output


def main():
    torch.set_num_threads(1)
    spec=json.loads(Path("/request.json").read_bytes())
    task=importlib.import_module("tasks."+spec["task"]+".reference")
    packages={name:Path("/"+name+".json") for name in spec["names"]}
    compiled={name:json.loads(p.read_bytes())["cases"] for name,p in packages.items()}
    records={}
    for key,shape in spec["cases"].items():
        m,n,k=shape
        def launch(name):
            row=compiled[name][key]
            graph=LaunchGraph(row["graph"],row["io"])
            op=prepare_launch(graph)
            if op is graph or row["shape"]!=shape:
                raise ValueError("unexpected execution")
            def call(*xs):
                out=torch.empty((m,n),device=xs[0].device,dtype=torch.float16)
                op(*xs,out)
                return out
            return call
        ops={name:launch(name) for name in packages}
        checks={name:[] for name in ops}
        hashes=[]
        for pattern in ["zeros","tail_probe","uniform"]:
            source=task.make_inputs(dict(M=m,N=n,K=k,pattern=pattern,seed=spec["input_id"]))
            hashes.append([hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in source])
            inputs=tuple(x.cuda() for x in source)
            task.validate_inputs(*inputs)
            ref=task.reference(*inputs)
            for name,fn in ops.items():
                args=tuple(x.clone() for x in inputs)
                status=inspect_output(args,inputs,fn(*args),ref,atol=task.TASK.atol,rtol=task.TASK.rtol)
                checks[name].append(status["status"])
        valid={name for name,v in checks.items() if v==["provisional_pass"]*3}
        ops["torch"]=task.reference
        valid.add("torch")
        timing={}
        for left,right in spec["pairs"]:
            if left in valid and right in valid:
                timing[left+"-"+right]=benchmark_weekly_pair(lambda:ops[left](*inputs),lambda:ops[right](*inputs))
        records[key]=dict(checks=checks,inputs=hashes,timing=timing)
    save(Path("/out/result.json"),dict(device=verify_assigned_device(),launch=prepared_launch_binding(),
         packages={name:digest(p) for name,p in packages.items()},records=records))


if __name__=="__main__":
    main()
