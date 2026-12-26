"""Run isolated BW1000 read/reduce controls. Never use their times for promotion."""
import argparse
import json
import math
from pathlib import Path
from statistics import median, quantiles
import subprocess

from runner.contract import ROOT
from runner.observation import digest
from runner.process import save

SOURCE = ROOT / "runner/native/reduce_probe.hip"
MODES = ("scalar_sink", "vector_sink", "wave", "block")
COMMAND = ["/opt/dtk/bin/hipcc", "-O3", "-std=c++17", "--offload-arch=gfx936",
           str(SOURCE), "-o", "/jit/controls"]


def summarize(log):
    samples = {str(n): {m: [] for m in MODES} for n in (4096, 8192)}
    for line in log.splitlines():
        if line.startswith("PROBE "):
            _, n, index, raw = line.split()
            value = float(raw)
            if index not in ("0","1","2","3") or not math.isfinite(value) or value <= 0:
                raise ValueError("invalid control")
            samples[n][MODES[int(index)]].append(value)
    for row in samples.values():
        for name, values in row.items():
            if len(values) != 9:
                raise ValueError("missing control group")
            q1, mid, q3 = quantiles(values, method="inclusive")
            row[name] = {"groups_us":values, "median_us":median(values), "riqr":(q3-q1)/mid}
    return samples


def run(folder):
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from optimization.isolation import IMAGE
    from runner.device import verify_assigned_device
    folder.mkdir(parents=True)
    device = verify_assigned_device()
    with device_slot(wait_seconds=60) as slot:
        cmd, _ = container(folder, memory="4g")
        log = run_container(folder, cmd + ["--cpuset-cpus", "16"],
                            ["-m","optimization.reduce_probe","--worker"], 120, slot)
    data = log.read_text()
    if [json.loads(s[7:]) for s in data.splitlines() if s.startswith("DEVICE ")] != [device]:
        raise ValueError("control device mismatch")
    result = dict(device=device, image=IMAGE, source=digest(SOURCE), command=COMMAND,
                  log=digest(log), samples=summarize(data), normal_benchmark=False)
    save(folder/"controls.json", result)
    print({n:{k:v["median_us"] for k,v in row.items()} for n,row in result["samples"].items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker",action="store_true")
    cli.add_argument("--folder",type=Path)
    args = cli.parse_args()
    if args.worker:
        from runner.device import verify_assigned_device
        print("DEVICE "+json.dumps(verify_assigned_device()), flush=True)
        subprocess.run(COMMAND, check=True)
        subprocess.run(["/jit/controls"], check=True)
    else:
        run(args.folder.resolve())
