import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import median, quantiles

import torch
from optimization.jobs import device_slot
from runner.device import verify_assigned_device
from runner.environment import pci_load_window
from runner.timing import weekly_summary


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(folder, kind, config, stream):
    ptr = ct.c_void_p
    if kind == "fma":
        grid, loops, chains = config
        launch = ct.CDLL(str(folder / "build/fma.so")).launch_fma
        launch.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_int, ct.c_float, ct.c_float, ptr]
        seed = (torch.arange(grid * 256, device="cuda") % 16).float()
        expected = chains * (seed + loops / 1024) + chains * (chains - 1) / 2
        out = torch.full_like(expected, float("nan"))
        args = (out.data_ptr(), grid, loops, chains, 1., 1 / 1024, stream.cuda_stream)
        work = grid * 256 * loops * chains * 2
    else:
        size, = config
        launch = ct.CDLL(str(folder / "build/copy.so")).launch_copy
        launch.argtypes = [ptr, ptr, ct.c_uint64, ct.c_int, ptr]
        expected = torch.rand(size // 4, device="cuda", dtype=torch.float32)
        out = torch.full_like(expected, float("nan"))
        args = (expected.data_ptr(), out.data_ptr(), size, 1, stream.cuda_stream)
        work = size * 2

    def call():
        if launch(*args):
            raise RuntimeError("HIP launch failed")

    def check():
        if not torch.equal(out, expected):
            raise ValueError("full output comparison failed")
    call()
    check()
    return call, check, work


def run(folder, kind, label):
    protocol = json.loads((folder / "protocol.json").read_text())
    for name, value in protocol["hashes"].items():
        if digest(folder / name) != value:
            raise ValueError("changed frozen input: " + name)
    device = verify_assigned_device()
    pci = device["pci_bus_id"]
    if pci != protocol["pci"]:
        raise ValueError("wrong physical device")
    target = folder / label
    target.mkdir()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    stream = torch.cuda.current_stream()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record(stream)
    end.record(stream)
    end.synchronize()
    meta = {"pid": os.getpid(), "device": device, "windows": [], "results": [],
            "protocol_sha256": digest(folder / "protocol.json"), "started": time.time()}
    def persist():
        (target / "report.json").write_text(json.dumps(meta, indent=2))
    def window(stage):
        # Give the PCI activity gauge time to decay after our own work.
        torch.cuda.synchronize()
        time.sleep(1)
        rows = pci_load_window(pci, samples=3, interval=.25)["samples"]
        clock_path = Path("/sys/bus/pci/devices") / pci / "pp_dpm_sclk"
        meta["windows"].append({"stage": stage, "samples": rows,
                                "sclk": clock_path.read_text() if clock_path.exists() else None})
        persist()
        if any(not 0 <= r["gpu_busy_percent"] <= 10 or
               r["vram_total_bytes"] - r["vram_used_bytes"] < 8 * 2**30 for r in rows):
            raise RuntimeError("PCI measurement window unavailable")

    with (target / "samples.csv").open("x", newline="") as handle:
        fields = ["kind", "config", "group", "sample", "metric", "us"]
        writer = csv.writer(handle)
        writer.writerow(fields)
        window("before")
        for config in protocol[kind]:
            key = "-".join(map(str, config))
            call, check, work = prepare(folder, kind, config, stream)
            for _ in range(protocol["warmup"]):
                call()
            torch.cuda.synchronize()
            samples, walls, groups = [], [], []
            for group in range(protocol["groups"]):
                singles = []
                for sample in range(protocol["calls"]):
                    start.record(stream)
                    call()
                    end.record(stream)
                    end.synchronize()
                    value = start.elapsed_time(end) * 1000
                    singles.append(value)
                    writer.writerow([kind, key, group, sample, "event_single", value])
                samples.extend(singles)
                groups.append(median(singles))
                begin = time.perf_counter_ns()
                for _ in range(protocol["calls"]):
                    call()
                torch.cuda.synchronize()
                wall = (time.perf_counter_ns() - begin) / protocol["calls"] / 1000
                walls.append(wall)
                writer.writerow([kind, key, group, "", "full_wall_group_mean", wall])
                handle.flush()
            check()
            stats = weekly_summary(samples)
            q1, _, q3 = quantiles(samples, n=4, method="inclusive")
            row = {"config": config, "work": work, "correct": True, "count": len(samples),
                   "event_us": stats["median_us"], "p90_us": stats["p90_us"],
                   "relative_iqr": (q3 - q1) / stats["median_us"],
                   "throughput": work / stats["median_us"] / (1e6 if kind == "fma" else 1e3),
                   "group_event_medians_us": groups, "wall_group_median_us": median(walls)}
            meta["results"].append(row)
            print(kind, key, round(row["throughput"], 4), flush=True)
            del call, check
            window("after-" + key)
    meta.update(completed=time.time())
    persist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=["fma", "copy"])
    parser.add_argument("label")
    args = parser.parse_args()
    selection = json.loads((args.folder / "device-selection.json").read_text())["selected"]
    pci = selection["pci_bus_id"]
    os.environ.update(HIP_VISIBLE_DEVICES=str(selection["runtime_index"]),
                      HLK_DEVICE_INDEX=str(selection["runtime_index"]), HLK_DEVICE_PCI=pci)
    lock = Path(__file__).resolve().parents[1] / "results/source_optimization" / (".card-" + pci.replace(":", "_") + ".lock")
    with device_slot(lock, wait_seconds=60):
        run(args.folder.resolve(), args.kind, args.label)
