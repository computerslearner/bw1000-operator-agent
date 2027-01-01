"""Run once per admitted PCI in an independent deployment. No task inputs or LLM calls."""
from __future__ import annotations

import argparse
import base64
import hashlib
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from agent.hip_forge_generation import save
from agent.hip_forge_runtime import read, require, sha
from optimization.hip_live_runner import admit_bw1000_compute_card
from optimization.jobs import device_slot
from runner.contract import ROOT
from scripts.hip_v7_qwen_baseline import CPU


def measured_rates(series):
    """Best sustained size by median group wall, not the fastest individual sample."""
    rates = {}
    for row in series:
        kind = row["kind"]
        duration = median(row["samples_us"])
        if kind == "launch_floor_us":
            rates[kind] = duration
        else:
            scale = 1000 if kind == "copy_gb_s" else 1e6
            rates[kind] = max(rates.get(kind, 0.), row["units"]/duration/scale)
    return rates


def _samples(fn):
    import torch
    for _ in range(20):
        fn()
    samples = []
    for _ in range(15):
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        for _ in range(50):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns()-start)/50000.)
    return samples


def _launch(folder):
    """Time a prepared single-wave one-store kernel through the same native launcher."""
    import torch
    from optimization.hip_compiler import DTKHipccBackend, prepare_hip_launch
    from runner.device_package import LaunchGraph, prepared_launch_binding
    source = ('#include <hip/hip_runtime.h>\nextern "C" __global__ void probe(float *p) '
              '{ if (threadIdx.x == 0) p[0] = 1.0f; }\n')
    elf = DTKHipccBackend().compile_code_object(source, folder, "probe").elf_bytes
    graph = {"binaries": [base64.b64encode(elf).decode("ascii")], "workspace": [],
             "calls": [dict(binary=0, symbol="probe", args=[0], grid=[1, 1, 1], block=[64, 1, 1], shared=0)]}
    op = prepare_hip_launch(LaunchGraph(graph, [[[1], "float32"]]))
    out = torch.zeros((1,), device="cuda")
    samples = _samples(lambda: op(out))
    require(out.item() == 1., "launch probe failed")
    return dict(kind="launch_floor_us", units=1, samples_us=samples, binding=prepared_launch_binding(),
                elf_sha256=hashlib.sha256(elf).hexdigest())


def collect(folder, pci, commit):
    import torch
    from runner.device import verify_assigned_device

    require(os.environ["HLK_FORBID_CTYPE_FALLBACK"] == "1" and verify_assigned_device()["pci_bus_id"] == pci,
            "calibration device mismatch")
    start = time.monotonic()
    series = []
    with torch.inference_mode():
        series.append(_launch(folder))
        for n in (2**25, 2**26):
            a = torch.full((n,), .25, device="cuda", dtype=torch.float32)
            b = torch.empty_like(a)
            series.append(dict(kind="copy_gb_s", units=2*a.numel()*a.element_size(), elements=n,
                               samples_us=_samples(lambda: b.copy_(a))))
        torch.backends.cuda.matmul.allow_tf32 = False
        for precision, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            for n in (2048, 4096):
                a = torch.randn((n, n), dtype=dtype, device="cuda")
                b = torch.randn_like(a)
                out = torch.empty_like(a)
                series.append(dict(kind=precision+"_tf_s", units=2*n**3, square_size=n,
                                   samples_us=_samples(lambda: torch.mm(a, b, out=out))))
    save(folder / "calibration.json", {
        "source": "measured", "pci": pci, "commit": commit, "formal_performance_eligible": False,
        "torch": torch.__version__, "seconds": time.monotonic()-start, "rates": measured_rates(series),
        "method": "20 warmups, 15 synchronized groups of 50, best median across sizes. One prepared store, "
                  "device copy (read+write logical bytes), dense mm (2*n^3 FLOPs, TF32 disabled).",
        "series": series, "selection": sha(folder / "device-selection.json")})


def calibration_path(card):
    return ROOT.parent / "observations/roofline" / f"card-{card}" / "calibration.json"


def calibration(card, pci, commit):
    path = calibration_path(card)
    data = read(path)
    receipt = path.with_name("device-selection.json")
    require(data["commit"] == commit and data["pci"] == pci == read(receipt)["selected"]["pci_bus_id"]
            and data["source"] == "measured" and data["selection"] == sha(receipt)
            and data["rates"] == measured_rates(data["series"]), "stale roofline calibration")
    return {"rates": data["rates"], "sha256": sha(path), "pci": pci, "path": str(path)}


def main():
    from scripts.hip_forge import deployment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=int, choices=sorted(CPU), required=True)
    card = parser.parse_args().card
    commit, _ = deployment(ROOT)
    folder = calibration_path(card).parent
    folder.mkdir(parents=True, exist_ok=False)
    selected, env = admit_bw1000_compute_card(folder / "device-selection.json", preferred_card=card, samples=5)
    require(selected["runtime_index"] == card, "requested calibration device unavailable")
    pci = selected["pci_bus_id"]
    env["HLK_FORBID_CTYPE_FALLBACK"] = "1"
    lock = ROOT.parent.parent / (".card-" + pci.replace(":", "_") + ".lock")
    with device_slot(lock) as slot:
        script = ("from pathlib import Path; import sys; from scripts.hip_forge_roofline import collect; "
                  "collect(Path(sys.argv[1]),sys.argv[2],sys.argv[3])")
        subprocess.run(["taskset", "-c", str(CPU[card]), sys.executable, "-B", "-c", script,
                        str(folder), pci, commit], env=env, cwd=ROOT, pass_fds=(slot,), check=True)
    print(calibration(card, pci, commit)["rates"])


if __name__ == "__main__":
    main()
