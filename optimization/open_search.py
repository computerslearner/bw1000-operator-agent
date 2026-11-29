"""Recoverable bounded source search with separately replaceable decision components."""
import argparse
import json
import time
from pathlib import Path

from agent.source_scoring import bound, receipt
from optimization.jobs import device_slot
from optimization.search_protocol import (Proposal, Ledger, HistoryUpdater, BudgetStop, BestSelector, canonical)
from optimization.search_providers import FiniteProposer, SourceFilter, DeviceObserver, prepare, process_costs
from runner.observation import digest
from runner.process import save
from runner.task_registry import get_task_adapter


def run(directory, *, task, baseline, proposals, budget, method="grid", seed=17, patience=None,
        proposer=None, candidate_filter=None, observer=None, updater=None, stop_rule=None, selector=None):
    directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    contract=get_task_adapter(task).contract_descriptor()
    bound(baseline)
    frozen={"schema_version":1,"task":task,"task_hash":contract["task_hash"],"baseline":baseline,
            "proposals":[p.to_dict() for p in proposals],"budget":budget,"method":method,"seed":seed,"patience":patience}
    if len({len(p.features) for p in proposals})>1:raise ValueError("proposal features use different schemas")
    proposer=proposer or FiniteProposer(proposals,method,seed)
    candidate_filter=candidate_filter or SourceFilter(task,contract["task_hash"])
    observer=observer or DeviceObserver(task,baseline)
    updater=updater or HistoryUpdater();stop_rule=stop_rule or BudgetStop(budget,patience=patience)
    selector=selector or BestSelector()
    with device_slot(directory/".search.lock"):
        spec_path=directory/"protocol.json";path=directory/"search.json"
        if spec_path.exists():
            if json.loads(spec_path.read_bytes())!=frozen:raise ValueError("frozen search identity changed")
        else:save(spec_path,frozen)
        state=json.loads(path.read_bytes()) if path.exists() else {
            "schema_version":1,"task":task,"task_hash":contract["task_hash"],"parent_id":json.loads(bound(baseline).read_bytes())["source_candidate_id"],
            "protocol":receipt(spec_path),"status":"ready","attempts":[],"ledger":{},"started_unix":time.time()}
        if state["protocol"]!=receipt(spec_path):raise ValueError("search protocol changed")
        for row in state["attempts"]:
            for key in ("evaluation","package"):
                if row.get(key):bound(row[key])
        if state["status"] in ("completed","unknown"):return path
        ledger=Ledger(state["ledger"])
        while not stop_rule.stop(state["attempts"],len(proposals)-len(state["attempts"])):
            if (directory/".pause-requested").exists():
                state["status"]="paused";break
            selected=proposer.propose(state["attempts"])
            if selected is None:break
            index,proposal=selected
            if not 0<=index<len(proposals) or proposal!=proposals[index] or any(r["proposal_index"]==index for r in state["attempts"]):
                raise ValueError("proposer returned an unknown or repeated slot")
            work=directory/("trial-"+str(len(state["attempts"])+1));work.mkdir(exist_ok=True)
            identity={"proposal_index":index,"key":proposal.key,"candidate_id":proposal.candidate,"manifest":proposal.manifest,
                      "plan":proposal.plan,"origin":proposal.origin,"vector":list(proposal.features),"wall_geomean_us":None}
            result_path=work/"result.json";intent=work/"intent.json"
            if result_path.exists():
                observation=json.loads(result_path.read_bytes())
                if any(observation[k]!=v for k,v in identity.items() if k!="wall_geomean_us"):
                    raise ValueError("observation identity changed")
            else:
                previous=next((r for r in state["attempts"] if r["key"]==proposal.key),None)
                rejection=candidate_filter.check(proposal)
                if intent.exists():
                    observation={**identity,"status":"unknown","error":"dispatch intent exists without a published result",
                                 "costs":process_costs(work)}
                elif previous:
                    observation={**identity,"status":"duplicate","duplicate_of":previous["key"],"costs":{}}
                elif rejection:
                    observation={**identity,"status":"rejected","error":rejection,"costs":{}}
                else:
                    save(intent,identity)
                    try:observation={**identity,**observer.observe(proposal,work)}
                    except (OSError,RuntimeError,ValueError,TimeoutError) as error:
                        observation={**identity,"status":"unknown","error":str(error)[:2000],"costs":process_costs(work)}
                save(result_path,observation)
            if observation["status"]=="unknown":
                observation.setdefault("costs",{})[str(work/"unresolved-cost") ]={"seconds":None,"model_tokens":0}
            for key,value in observation.get("costs",{}).items():ledger.record(key,value)
            equivalent=next((r for r in state["attempts"] if observation.get("device_signature")
                             and r.get("device_signature")==observation["device_signature"]),None)
            if equivalent:observation["device_equivalent_to"]=equivalent["key"]
            state["attempts"]=updater.update(state["attempts"],observation)
            state["ledger"]=ledger.records;state["cost"]=ledger.summary()
            state["best_for_confirmation"]=selector.select(state["attempts"])
            state["status"]="unknown" if observation["status"]=="unknown" else "ready"
            save(path,state)
            if state["status"]=="unknown":break
        if state["status"] not in ("paused","unknown"):state["status"]="completed"
        state["actual_attempts"]=len(state["attempts"])
        state["space_exhausted"]=len(state["attempts"])==len(proposals)
        state["budget_prefixes"]=[]
        for prefix in sorted(set([budget,*[b for b in (16,32,64) if b<=budget]])):
            history=state["attempts"][:prefix];best=selector.select(history)
            state["budget_prefixes"].append({"requested_budget":prefix,"actual_attempts":len(history),
                "best_key":best["key"] if best else None,"best_us":best["wall_geomean_us"] if best else None})
        state["formal_performance_eligible"]=False
        state["promoted"]=False
        save(path,state);return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config",type=Path);parser.add_argument("directory",type=Path)
    args=parser.parse_args();config=json.loads(args.config.read_bytes())
    if set(config)!={"task","baseline","sources","budget","method","seed"}:parser.error("invalid search config fields")
    proposals=prepare(config["task"],config["baseline"],config["sources"])
    path=run(args.directory,proposals=proposals,**{k:v for k,v in config.items() if k!="sources"})
    print(json.dumps({"report":str(path),"sha256":digest(path)}))


if __name__=="__main__":main()
