"""Paired independent first responses using the normal generation and delivery paths."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from agent import generation
from optimization.generation_contract_study import admission
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.device_pool import binding_environment
from runner.observation import digest
from runner.process import save
from runner.task_registry import get_task_adapter


def read(path):
    return json.loads(Path(path).read_bytes())


def verify_pair_requests(a, b):
    import copy
    control, treatment = copy.deepcopy(a), copy.deepcopy(b)
    payload = json.loads(treatment["messages"][-1]["content"])
    if not payload.pop("first_draft_guidance", None):
        raise ValueError("missing treatment")
    if json.loads(control["messages"][-1]["content"]) != payload:
        raise ValueError("different contracts across arms")
    treatment["messages"][-1]["content"] = control["messages"][-1]["content"]
    if control != treatment:
        raise ValueError("different model settings across arms")


def freeze(root):
    if (root / "freeze.json").exists():
        raise FileExistsError("protocol is already frozen")
    from agent.first_draft import GUIDES
    fusion = "matmul_bias_silu_v1"
    others = sorted(set(GUIDES) - {fusion})
    tasks = [fusion, *others[:2], fusion, *others[2:4], fusion, *others[4:6], fusion, others[6], fusion, fusion]
    seeds = [32003,32009,32027,32029,32051,32057,32059,32063,32069,32077,32083,32089,32099]
    used = set()
    for path in generation.RUNS.glob("*/prepared_request.json"):
        used.add(read(path).get("seed"))
    if used.intersection(seeds):
        raise ValueError("previously used seed")
    pairs, dependencies = [], {}
    fusion_index = ordinary_index = 0
    for index, (task, seed) in enumerate(zip(tasks, seeds), 1):
        if task == fusion:
            ordinal = fusion_index
            fusion_index += 1
        else:
            ordinal = ordinary_index
            ordinary_index += 1
        pair = {"id": f"p{index:02}", "task":task, "seed":seed, "phase":"primary" if index <= 11 else "confirmation",
                "order":"AB" if ordinal % 2 == 0 else "BA", "runs":{}}
        requests = {}
        for arm in pair["order"]:
            work = root / pair["id"] / arm
            work.mkdir(parents=True, exist_ok=True)
            cfg = read(generation.CONTRACT_CONFIG if arm == "A" else ROOT / "configs/source_generation_simple.json")
            model = cfg["model"]
            model["seed"] = seed
            save(work / "config.json", cfg)
            prompt = generation.context(get_task_adapter(task), include_contract=True, policy=model["generation_policy"], feedback=model["generation_feedback"])
            requests[arm] = generation.generation_advisor(model).request_data(prompt)
            save(work / "preview.json",requests[arm])
            for name in ("config.json","preview.json"):
                dependencies[str((work/name).relative_to(root))] = digest(work/name)
            pair["runs"][arm]=report_run_id()
        verify_pair_requests(requests["A"], requests["B"])
        pairs.append(pair)
    protocol = {"pairs":pairs,"physical_request_cap":78,"per_arm_total":3,"max_concurrent_requests":2,
                "selected_pci":read(root/"device-selection.json")["selected"]["pci_bus_id"],
                "primary":"independent first response verified on device", "decision":"fusion primary B>=3/4 and B-A>=2; confirmation B=2/2; fusion all-six final B>=A; no known invalid outputs released",
                "budget_includes_unknown":True,"speed_gate":False, "paired_preview_check":True}
    save(root / "protocol.json", protocol)
    paths = ["agent/first_draft.py","agent/generation_contract.py","agent/generation_flow.py","agent/generation.py",
             "agent/generation_evidence.py","agent/generation_abi_validation.py","optimization/first_draft_study.py",
             "configs/source_generation_contract.json","configs/source_generation_simple.json"]
    for name in ("protocol.json","device-selection.json","design.md"):
        dependencies[name] = digest(root/name)
    save(root/"freeze.json",{"source":{k:digest(ROOT/k) for k in paths}, "artifacts":dependencies,
                             "unix":time.time(), "parent":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


def worker(root,pair,arm):
    rid=pair["runs"][arm]
    work=root/pair["id"]/arm
    path=generation.RUNS/rid
    if (work/"trial.json").exists():
        return
    if path.exists():
        state=read(path/"generation.json")
        if state.get("status") in ("running","awaiting_model","rechecking"):
            raise RuntimeError("existing in-flight run; inspect before recovery")
        if state.get("model_calls",0)<3 and state.get("status") in {"failed","numeric_fail","compile_fail","counterexample_fail","model_invalid","preflight_failed"}:
            raise RuntimeError("recorded incomplete repair trajectory; inspect before recovery")
    else:
        state=generation.run_bounded(pair["task"],budget=3,config_path=work/"config.json",run_id=rid)
    if read(path/"prepared_request.json") != read(work/"preview.json") or read(path/"request.json") != read(work/"preview.json"):
        raise ValueError("first actual request differs from frozen preview")
    for attempt in state["attempts"][1:]:
        actual=read(Path(attempt["directory"])/"request.json")
        if "first_draft_guidance" in json.loads(actual["messages"][-1]["content"]):
            raise ValueError("first-draft policy in repair")
    passed = state["status"]=="provisional_pass"
    if passed:
        generation.deliver(rid)
        state=read(path/"generation.json")
        if not state.get("independent_generated_deliverable"):
            raise ValueError("unqualified model source")
    first=state["attempts"][0]
    result={"pair":pair["id"],"arm":arm,"task":pair["task"],"seed":pair["seed"],"phase":pair["phase"],
            "run_id":rid,"first_status":first["status"],"first_correct":bool(passed and state["model_calls"]==1),
            "final_status":state["status"],"correct":passed,"calls":state["model_calls"],"candidate":state.get("candidate"),
            "state_sha256":digest(path/"generation.json"),"validation":state.get("independent_validation"),
            "delivery":state.get("delivery_receipt")}
    save(work/"trial.json",result)
    print(json.dumps(result),flush=True)


def suite(root):
    seal=read(root/"freeze.json")
    for owner,entries in [(ROOT,seal["source"]),(root,seal["artifacts"])]:
        for name,expected in entries.items():
            if digest(owner/name)!=expected:
                raise ValueError("freeze mismatch: "+name)
    selected=read(root/"device-selection.json")["selected"]
    env=binding_environment(selected)
    env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONPATH=str(ROOT),PYTHONUNBUFFERED="1")
    with device_slot(root/".controller.lock"):
        for pair in read(root/"protocol.json")["pairs"]:
            work=root/pair["id"]
            if all((work/a/"trial.json").exists() for a in pair["order"]):
                continue
            admission(root,work)
            opened=[]
            try:
                for arm in pair["order"]:
                    if (work/arm/"trial.json").exists():
                        continue
                    log=(work/arm/"worker.log").open("a")
                    process=subprocess.Popen([sys.executable,"-m","optimization.first_draft_study",str(root),
                                              "--pair",pair["id"],"--arm",arm],stdout=log,stderr=subprocess.STDOUT,env=env)
                    opened.append((process,log))
                    req=generation.RUNS/pair["runs"][arm]/"request.json"
                    while not req.exists() and process.poll() is None:
                        time.sleep(0.2)
                codes=[proc.wait() for proc,_ in opened]
                if any(codes):
                    raise RuntimeError(f"{pair['id']} worker exits {codes}")
            finally:
                for _,log in opened:
                    log.close()
            results=[read(work/a/"trial.json") for a in "AB"]
            print(pair["id"],pair["task"],[(r["first_correct"],r["correct"],r["calls"]) for r in results],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--freeze",action="store_true")
    parser.add_argument("--pair")
    parser.add_argument("--arm",choices=("A","B"))
    args=parser.parse_args()
    root=args.root.resolve()
    if args.freeze:
        freeze(root)
    elif args.pair:
        pair=next(p for p in read(root/"protocol.json")["pairs"] if p["id"]==args.pair)
        worker(root,pair,args.arm)
    else:
        suite(root)
