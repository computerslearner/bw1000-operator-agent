"""Resume one pinned experiment after transient contention, retaining each dispatch receipt."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from agent.generation import read
from optimization.jobs import device_slot
from runner.contract import ROOT
from runner.device_pool import scan

MODULES={"regression":"agent.body_acceptance","transfer":"agent.holdout",
         "starts":"agent.study_starts","search":"agent.study_search"}


def retryable(log,kind,out):
    if any(token in log for token in ("no card meets the frozen load and free-memory limits",
            "HCU reviewed-job slot is busy")):
        return True
    if kind!="starts" or "truncated or incomplete model response" not in log:
        return False
    for row in read(out/"plan.json")["starts"]:
        trial=out/(row["key"]+"-"+str(row["index"]))
        if (trial/"result.json").exists():
            continue
        path=ROOT/"results/source_generation"/row["run"]/"generation.json"
        if not path.exists():
            return False
        state=read(path)
        return state["status"]=="failed" and 1<=state["model_calls"]<=3
    return False


def run(out,kind,pci):
    work=out/("resume-"+kind)
    work.mkdir(exist_ok=True)
    devices=read(ROOT/"env/device_mapping.json")["devices"]
    if pci not in {d["pci_bus_id"] for d in devices}:
        raise ValueError("unknown device")
    with device_slot(work/"job.lock"):
        while True:
            card,=[r for r in scan(devices,samples=12,interval=2) if r["pci_bus_id"]==pci]
            if not card["samples"] or any(None in (s["gpu_busy_percent"],s["vram_total_bytes"],s["vram_used_bytes"])
                     or s["gpu_busy_percent"]>10 or
                     s["vram_total_bytes"]-s["vram_used_bytes"]<8*1024**3 for s in card["samples"]):
                time.sleep(90)
                continue
            name=str(time.time_ns())
            log=work/(name+".log")
            cmd=[sys.executable,"-m","runner.device_pool","--record",str(work/(name+".json")),
                 "--pci",pci,"--","taskset","-c","16",sys.executable,"-u","-m",MODULES[kind],str(out)]
            print("attempt",log,flush=True)
            with log.open("x") as f:
                result=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT)
            if result.returncode==0:
                print("completed",kind,flush=True)
                return
            text=log.read_text(errors="replace")
            if not retryable(text,kind,out):
                raise RuntimeError(text[-1200:])
            time.sleep(90)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("kind",choices=MODULES)
    cli.add_argument("pci")
    args=cli.parse_args()
    run(args.out.resolve(),args.kind,args.pci)
