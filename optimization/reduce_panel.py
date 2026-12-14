"""Development-only extrapolation of one frozen 8192-column schedule to unseen rows."""
import json
from pathlib import Path
from statistics import quantiles

from runner.observation import digest
from runner.process import save

ROWS = (256, 511, 1025, 1536, 3073, 4096)


def geometry():
    return {f"{m}x8192":{"key":f"{m}x8192","shape":[m,8192],
                          "io":[[[m,8192],"float16"],[[m,1],"float32"]]} for m in ROWS}


def worker():
    import torch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph, prepare_launch, prepared_launch_binding
    from runner.timing import benchmark_weekly_pair
    torch.set_num_threads(1)
    device = verify_assigned_device()
    paths = [Path("/left.json"),Path("/right.json")]
    packages = [json.loads(path.read_bytes()) for path in paths]
    gen = torch.Generator().manual_seed(60712)
    results = {}
    selected = json.loads(Path("/eligible.json").read_bytes())
    for key, spec in geometry().items():
        if key not in selected:
            continue
        calls = []
        for package in packages:
            row = package["cases"][key]
            graph = LaunchGraph(row["graph"],row["io"])
            op = prepare_launch(graph)
            if op is graph:
                raise ValueError("fallback launcher")
            calls.append(op)
        m,n = spec["shape"]
        source = (torch.rand((m,n),generator=gen)*2-1).half()
        x = source.cuda()
        def wrap(kernel):
            def call():
                y = torch.empty((m,1),device="cuda",dtype=torch.float32)
                kernel(x,y)
                return y
            return call
        a,b = map(wrap,calls)
        ref, test = a().cpu(), b().cpu()
        if not torch.isfinite(ref).all() or not torch.equal(test.view(torch.int32),ref.view(torch.int32)):
            raise ValueError("G0 parity failed: "+key)
        if not torch.equal(source,x.cpu()):
            raise ValueError("input changed")
        results[key] = benchmark_weekly_pair(a,b)
    save(Path("/out/pair.json"),dict(device=device,launch=prepared_launch_binding(),
        packages=[digest(p) for p in paths],timing=results))


def summary(data, selected=None):
    def side(x):
        values = x["wall_group_mean_us"]
        low,mid,high = quantiles(values["samples_us"],method="inclusive")
        if len(values["samples_us"]) != 15 or mid != values["median_us"] or mid <= 0:
            raise ValueError("bad timing group")
        return dict(median_us=mid,relative_iqr=(high-low)/mid)
    if set(data["timing"]) != set(geometry() if selected is None else selected):
        raise ValueError("incomplete panel")
    shapes = {}
    for name,row in data["timing"].items():
        a,b = side(row["reference"]),side(row["candidate"])
        shapes[name] = dict(reference=a,candidate=b,speedup=a["median_us"]/b["median_us"])
    return dict(shapes=shapes)


if __name__ == "__main__":
    worker()
