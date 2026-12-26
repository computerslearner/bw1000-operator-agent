"""Additional bit-pattern check against the bound G0. Only device packages enter the worker."""
import json
from pathlib import Path

from runner.observation import digest
from runner.process import save

CASE = "2048x8192"
PATTERNS = ("uniform_a", "uniform_b", "cancel", "mixed", "edges")


def worker():
    import torch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph, prepare_launch, prepared_launch_binding
    torch.set_num_threads(1)
    device = verify_assigned_device()
    paths = (Path("/original.json"), Path("/child.json"))
    calls = []
    for path in paths:
        case = json.loads(path.read_bytes())["cases"][CASE]
        if case["io"] != [[[2048,8192],"float16"],[[2048,1],"float32"]]:
            raise ValueError("unexpected L04 data")
        graph = LaunchGraph(case["graph"],case["io"])
        kernel = prepare_launch(graph)
        if kernel is graph:
            raise ValueError("expected prepared launcher")
        calls.append(kernel)
    gen = torch.Generator().manual_seed(60711)
    checks = {}
    for pattern in PATTERNS:
        x = (torch.rand((2048,8192), generator=gen)*2-1).half()
        if pattern == "cancel":
            x[:,4096:] = -x[:,:4096]
            x[:,-1] += .001
        elif pattern == "mixed":
            x[:,::3] *= 2048
            x[:,1::3] /= 2048
        elif pattern == "edges":
            x.zero_()
            x[torch.arange(2048),torch.arange(2048)*4+3] = 1
            x[:,::1024] += .5
        data = x.cuda()
        outputs = []
        for kernel in calls:
            y = torch.full((2048,1),float("nan"),device="cuda")
            kernel(data,y)
            result = y.cpu()
            if not torch.isfinite(result).all() or not torch.equal(data.cpu(),x):
                raise ValueError("nonfinite or modified input")
            outputs.append(result.view(torch.int32))
        checks[pattern] = int((outputs[0] != outputs[1]).sum())
    print("PARITY="+json.dumps(dict(device=device, packages=[digest(p) for p in paths],
                                    launch=prepared_launch_binding(), mismatched_rows=checks)))


def verify(folder, original, candidate, baseline, slot):
    from optimization.device_worker import container, run_container
    from optimization.isolation import IMAGE
    cmd, bind = container(folder, memory="4g")
    bind(original, "/original.json")
    bind(candidate, "/child.json")
    log = run_container(folder,cmd+["--cpuset-cpus","16"],["-m","optimization.reduce_parity"],120,slot)
    result, = [json.loads(s[7:]) for s in log.read_text().splitlines() if s.startswith("PARITY=")]
    counts = result["mismatched_rows"]
    if (result["device"] != baseline["device"] or baseline["scoring_image"] != IMAGE
            or result["launch"] != baseline["launch_binding"]
            or result["packages"] != [baseline["device_packages"][baseline["source_candidate_id"]], digest(candidate)]
            or digest(original) != result["packages"][0] or set(counts) != set(PATTERNS)
            or any(type(v) is not int or not 0 <= v <= 2048 for v in counts.values())):
        raise ValueError("parity evidence mismatch")
    result.update(worker=digest(Path(__file__)), log=digest(log), passed=not any(counts.values()))
    save(folder/"parity.json",result)
    return result


if __name__ == "__main__":
    worker()
