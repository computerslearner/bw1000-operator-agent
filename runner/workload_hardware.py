"""Bounded launch and effective-copy-bandwidth references, separate from operator claims."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time
import torch
from optimization.workload_study import freeze
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.environment import pci_load_window
from runner.observation import digest
from runner.process import save,run_command
from runner.workload_measure import normal_pair


@torch.inference_mode()
def run(folder):
    spec=freeze(folder);os.sched_setaffinity(0,spec["config"]["cpu"]);torch.set_num_threads(1)
    device=verify_assigned_device()
    if device["pci_bus_id"]!=spec["pci"]:raise ValueError("hardware benchmark moved device")
    out=folder/"hardware-baselines";out.mkdir(exist_ok=True)
    if (out/"report.json").exists():raise ValueError("hardware observation already exists")
    binary=out/"probe.so";source=ROOT/"scripts/probe_workload.cpp"
    argv=["/opt/dtk/hip/bin/hipcc","--offload-arch=gfx936","-O3","-shared","-fPIC",str(source),"-o",str(binary)]
    proc=run_command(argv,out/"compile.log",timeout_seconds=120,output_limit_bytes=2**20)
    save(out/"compile-process.json",{**proc,"command":argv})
    if proc["status"]!="passed":raise ValueError("hardware baseline failed to compile")
    lib=ctypes.CDLL(str(binary));lib.launch_empty.argtypes=[ctypes.c_void_p]
    lib.launch_copy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64,ctypes.c_int,ctypes.c_void_p]
    stream=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    def empty():
        if lib.launch_empty(stream):raise RuntimeError("empty launch failed")
    result={"protocol_sha256":digest(folder/"protocol.json"),"device":device,"source_sha256":digest(source),
            "binary_sha256":digest(binary),"load_before":pci_load_window(device["pci_bus_id"],samples=5),
            "empty_launch":normal_pair(empty,empty),"copy":[],"interpretation":"logical read+write bytes, not measured DRAM bytes; no exclusive-access or saturation claim"}
    for size in spec["config"]["hardware_bench"]["sizes_bytes"]:
        a=torch.arange(size//4,device="cuda",dtype=torch.float32);b=torch.empty_like(a)
        def copy(x,y,vector):
            if lib.launch_copy(x.data_ptr(),y.data_ptr(),size,vector,stream):raise RuntimeError("copy launch failed")
        scalar=lambda:copy(a,b,0);vector=lambda:copy(a,b,1)
        vector();torch.cuda.synchronize()
        if not torch.equal(a,b):raise ValueError("copy data mismatch")
        pair=normal_pair(scalar,vector)
        def allocated():
            y=torch.empty_like(a);copy(a,y,1);return y
        full=normal_pair(vector,allocated)
        ring=[(torch.clone(a),torch.empty_like(a)) for _ in range(4)];cursor=[0]
        def rotate():
            x,y=ring[cursor[0]%4];cursor[0]+=1;copy(x,y,1)
        rotation=normal_pair(vector,rotate)
        # Eviction is a reproducible cache-state proxy; no cache-size assumption is made.
        flush=torch.empty(256*2**20//4,device="cuda",dtype=torch.float32)
        aevent,bevent=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        cold=[]
        for _ in range(15):
            flush.fill_(1);torch.cuda.synchronize();aevent.record();vector();bevent.record();bevent.synchronize();cold.append(aevent.elapsed_time(bevent)*1000)
        row={"payload_bytes":size,"logical_read_write_bytes":2*size,"scalar_vs_vector":pair,"preallocated_vs_allocated":full,
             "reuse_vs_four_buffer_rotation":rotation,"rotation_total_input_output_bytes":size*8,"eviction_proxy_event_us":cold,
             "grid_scalar":[(size//4+255)//256,1,1],"grid_vector":[(size//16+255)//256,1,1],"block":[256,1,1]}
        for mode,pairing,arm in (("hot",pair,"candidate"),("allocate",full,"candidate"),("rotation",rotation,"candidate")):
            row[mode+"_normal_effective_GB_per_s"]=2*size/(pairing[arm]["median_us"]*1000)
            row[mode+"_event_effective_GB_per_s"]=2*size/(pairing["event_diagnostic"][arm]["event"]["median_us"]*1000)
        result["copy"].append(row);save(out/"report.json",result)
        print("copy",size,row["hot_normal_effective_GB_per_s"],flush=True)
        del ring,flush,a,b
    result["load_after"]=pci_load_window(device["pci_bus_id"],samples=5);result["status"]="measured_reference"
    save(out/"report.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);args=p.parse_args();run(args.folder.resolve())
