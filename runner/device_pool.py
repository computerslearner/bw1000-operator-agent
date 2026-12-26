"""Read-only eight-card discovery and immutable, process-local test placement."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from runner.contract import ROOT
from runner.process import save

MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def enumerate_hip():
    if any(os.environ.get(key) for key in MASKS):
        raise ValueError("HIP inventory must run in an unmasked subprocess")
    library = ctypes.CDLL("/opt/dtk/hip/lib/libamdhip64.so")
    count = ctypes.c_int()
    if library.hipGetDeviceCount(ctypes.byref(count)):
        raise RuntimeError("HIP device enumeration failed")
    library.hipDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    result = []
    for index in range(count.value):
        bus = ctypes.create_string_buffer(64)
        if library.hipDeviceGetPCIBusId(bus, 64, index):
            raise RuntimeError("HIP PCI query failed")
        result.append({"runtime_index": index, "pci_bus_id": bus.value.decode().lower()})
    return result


def scan(devices, *, samples=5, interval=0.25, sysfs=Path("/sys/bus/pci/devices")):
    rows = [{**row, "samples": []} for row in devices]
    fields = {"gpu_busy_percent":"gpu_busy_percent", "mem_busy_percent":"mem_busy_percent",
              "vram_used_bytes":"mem_info_vram_used", "vram_total_bytes":"mem_info_vram_total"}
    for turn in range(samples):
        for row in rows:
            sample = {"unix_time": time.time()}
            for name, filename in fields.items():
                try:
                    sample[name] = int((sysfs/row["pci_bus_id"]/filename).read_text().strip())
                except (OSError, ValueError):
                    sample[name] = None
            row["samples"].append(sample)
        if turn+1 < samples:
            time.sleep(interval)
    return rows


def choose(rows, *, min_free_bytes, max_busy):
    if (len(rows) != 8 or len({r["pci_bus_id"] for r in rows}) != 8
            or {r["runtime_index"] for r in rows} != set(range(8))):
        raise ValueError("expected eight unique HIP and PCI identities")
    if type(min_free_bytes) is not int or min_free_bytes <= 0 or type(max_busy) is not int or not 0 <= max_busy <= 100:
        raise ValueError("invalid device admission policy")
    eligible = []
    for row in rows:
        values = row["samples"]
        complete = bool(values) and all(
            type(s.get("gpu_busy_percent")) is int and 0 <= s["gpu_busy_percent"] <= max_busy
            and type(s.get("vram_used_bytes")) is int and type(s.get("vram_total_bytes")) is int
            and 0 <= s["vram_used_bytes"] <= s["vram_total_bytes"]
            and s["vram_total_bytes"]-s["vram_used_bytes"] >= min_free_bytes for s in values)
        if complete:
            rank = (max(s["gpu_busy_percent"] for s in values),
                    max(s["vram_used_bytes"] for s in values), row["runtime_index"])
            eligible.append((rank, row))
    if not eligible:
        raise RuntimeError("no card meets the frozen load and free-memory limits")
    return min(eligible, key=lambda item: item[0])[1]


def binding_environment(selected):
    env = os.environ.copy()
    for name in MASKS:
        env.pop(name, None)
    env.update(HIP_VISIBLE_DEVICES=str(selected["runtime_index"]),
               HLK_DEVICE_INDEX=str(selected["runtime_index"]), HLK_DEVICE_PCI=selected["pci_bus_id"])
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enumerate", action="store_true")
    parser.add_argument("--record", type=Path)
    parser.add_argument("--pci", help="Require this physical card after full inventory and normal admission checks")
    parser.add_argument("--min-free-gib", type=int, default=8)
    parser.add_argument("--max-busy", type=int, default=10)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.enumerate:
        print(json.dumps(enumerate_hip()))
        return
    if args.record is None or args.record.exists():
        parser.error("provide a new immutable --record path for this run")
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x") as stream:
        json.dump({"status":"discovering", "started_unix":time.time()}, stream)
    env = os.environ.copy()
    for name in MASKS:
        env.pop(name, None)
    discovery = subprocess.run([sys.executable, "-m", "runner.device_pool", "--enumerate"],
                               env=env, check=True, capture_output=True, text=True, timeout=30)
    devices = json.loads(discovery.stdout)
    mapping = json.loads((ROOT/"env/device_mapping.json").read_bytes())
    if devices != mapping["devices"]:
        raise ValueError("live HIP to PCI mapping differs from the registered inventory")
    rows = scan(devices)
    record = {"schema_version":1, "observations":rows, "source":"host PCI sysfs and unmasked HIP enumeration",
              "policy":{"max_gpu_busy_percent":args.max_busy, "min_free_bytes":args.min_free_gib*2**30,
                        "rank":["max_gpu_busy_percent","max_vram_used_bytes","runtime_index"]},
              "mem_busy_note":"raw field retained; no interpretation or admission threshold validated",
              "exclusive_access":False}
    try:
        eligible = rows
        if args.pci:
            record["policy"]["required_pci"] = args.pci
            eligible = [r if r["pci_bus_id"] == args.pci else {**r, "samples": []} for r in rows]
        selected = choose(eligible, min_free_bytes=args.min_free_gib*2**30, max_busy=args.max_busy)
    except (RuntimeError, ValueError) as error:
        save(args.record, {**record, "status":"unavailable", "reason":str(error)})
        raise
    record.update(status="selected", selected=selected)
    save(args.record, record)
    print(json.dumps({"record":str(args.record), "selected":selected["pci_bus_id"]}), flush=True)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if command:
        from optimization.jobs import device_slot
        lock = ROOT/"results/source_optimization"/(".card-"+selected["pci_bus_id"].replace(":","_")+".lock")
        with device_slot(lock) as slot:
            fresh = scan(devices, samples=2)
            chosen = next(r for r in fresh if r["pci_bus_id"] == selected["pci_bus_id"])
            choose([chosen if r["pci_bus_id"] == chosen["pci_bus_id"] else
                    {**r,"samples":[]} for r in fresh],
                   min_free_bytes=args.min_free_gib*2**30,max_busy=args.max_busy)
            dispatch = args.record.with_name(args.record.stem+".dispatch.json")
            save(dispatch, {"device_selection":str(args.record.resolve()), "fresh_observations":fresh,
                            "command":command, "selected_pci_bus_id":chosen["pci_bus_id"],
                            "status":"started", "started_unix":time.time()})
            result = subprocess.run(command, env=binding_environment(selected), pass_fds=(slot,))
            value = json.loads(dispatch.read_bytes())
            save(dispatch, {**value, "status":"completed", "returncode":result.returncode,
                            "ended_unix":time.time()})
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
