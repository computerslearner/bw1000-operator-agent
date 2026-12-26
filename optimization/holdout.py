"""Isolated fresh-geometry scoring, using only device packages and the task reference."""
import hashlib
import importlib
import json
from pathlib import Path

from runner.device import verify_assigned_device
from runner.device_package import LaunchGraph,prepare_launch,prepared_launch_binding
from runner.observation import digest
from runner.process import save
from runner.timing import benchmark_weekly_pair
from runner.weekly import inspect_output


def inputs(module,shape,pattern,seed):
    return module.make_inputs(dict(zip(module.TASK.dimensions,shape),pattern=pattern,seed=seed))


def main():
    import torch
    torch.set_num_threads(1)
    request = json.loads(Path("/request.json").read_bytes())
    task = importlib.import_module("tasks."+request["task"]+".reference")
    package = Path("/panel.json")
    compiled = json.loads(package.read_bytes())["cases"]
    rows = {}
    for key,shape in request["cases"].items():
        row = compiled[key]
        if row["shape"]!=shape:
            raise ValueError("unexpected geometry")
        op = prepare_launch(LaunchGraph(row["graph"],row["io"]))
        def call(*args):
            out = torch.empty(task.TASK.output_shape(args),device=args[0].device,
                              dtype=getattr(torch,task.TASK.output_dtype))
            op(*args,out)
            return out
        checks,hashes = [],[]
        for pattern in ("zeros","tail_probe","uniform"):
            tensors = inputs(task,shape,pattern,request["seed"])
            hashes.append([hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in tensors])
            xs = tuple(x.cuda() for x in tensors)
            task.validate_inputs(*xs)
            ref = task.reference(*xs)
            args = tuple(x.clone() for x in xs)
            status = inspect_output(args,xs,call(*args),ref,atol=task.TASK.atol,rtol=task.TASK.rtol)
            checks.append(status["status"])
        pair = None
        if checks==["provisional_pass"]*3:
            pair = benchmark_weekly_pair(lambda:task.reference(*xs),lambda:call(*xs))
        rows[key] = dict(checks=checks,hashes=hashes,timing=pair)
    save(Path("/out/result.json"),dict(device=verify_assigned_device(),launch=prepared_launch_binding(),
         package=digest(package),request=digest(Path("/request.json")),rows=rows))


if __name__=="__main__":
    main()
