"""Bind HIP capabilities, toolchain commands and PCI load to a selected test run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from runner.contract import ROOT
from runner.observation import digest
from runner.process import run_command, save


def collect(directory):
    from optimization.jobs import device_slot
    from runner.device import verify_assigned_device
    from runner.environment import pci_load_window
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/"hardware.json").exists():
        raise ValueError("hardware capture already exists")
    with device_slot(wait_seconds=60):
        source = ROOT/"scripts/probe_hardware.cpp"
        binary = directory/"probe_hardware"
        command = ["/opt/dtk/hip/bin/hipcc", str(source), "--offload-arch=gfx936", "-o", str(binary)]
        process = run_command(command, directory/"compile.log", timeout_seconds=120,
                              output_limit_bytes=1024**2)
        save(directory/"compile-process.json", process)
        if process["status"] != "passed" or process["returncode"]:
            raise RuntimeError("HIP capability probe did not compile")
        output = subprocess.run([str(binary)], check=True, capture_output=True, text=True, timeout=30)
        properties = json.loads(output.stdout)
        device = verify_assigned_device()
        if properties["pci_bus_id"].lower() != device["pci_bus_id"].lower():
            raise ValueError("HIP property and verified PCI identities differ")
        tools = {}
        for name, argv in {
            "hipcc":["/opt/dtk/hip/bin/hipcc","--version"],
            "hipprof":["/opt/dtk/bin/hipprof","--version"],
            "tilelang_git":["git","-C",str(ROOT/"third_party/tilelang-hygon"),"rev-parse","HEAD"],
            "project_git":["git","rev-parse","HEAD"]}.items():
            r = subprocess.run(argv, capture_output=True, text=True, timeout=15)
            tools[name] = {"command":argv,"returncode":r.returncode,"stdout":r.stdout,"stderr":r.stderr}
        import torch
        record = {"schema_version":1, "device":device, "hip_properties":properties,
                  "property_source":"DTK hipDeviceProp_t; byte, kHz and bit units in field names",
                  "source_sha256":digest(source), "probe_sha256":digest(binary),
                  "torch":str(torch.__version__), "hip":torch.version.hip,
                  "python":sys.version, "tools":tools, "captured_unix":time.time(),
                  "cpu_affinity":sorted(os.sched_getaffinity(0)),
                  "load":pci_load_window(device["pci_bus_id"], samples=5),
                  "physical_register_liveness":None,"measured_dram_bytes":None,"measured_occupancy":None}
        save(directory/"hardware.json", record)
        return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory",type=Path)
    print(json.dumps(collect(cli.parse_args().directory)))
