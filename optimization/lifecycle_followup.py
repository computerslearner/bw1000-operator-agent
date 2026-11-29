"""Collect post-transform Profile and PMC observations without feeding the ablation."""
import argparse
import json
from pathlib import Path

from analysis.lifecycle_evidence import analyze
from analysis.pmc_fields import bind as bind_pmc
from optimization.candidates import CandidateStore
from optimization.hardware_probe import probe
from optimization.lifecycle_study import bound,capture,read,ref
from runner.process import save


def followup(folder):
    spec=read(folder/"protocol.json")
    result=read(folder/"novel-results.json")
    if not result["complete"]:raise ValueError("novel source measurements are incomplete")
    valid=[r for r in result["rows"] if r["status"]=="provisional_pass"]
    if not valid:
        output={"status":"no_correct_novel_candidate","used_for_ablation":False}
        save(folder/"novel-followup.json",output)
        return output
    best=min(valid,key=lambda r:r["wall_us"])
    item=next(r for r in spec["novel"]["items"] if r["key"]==best["key"])
    task=spec["novel"]["task"]
    row=capture(folder,spec,"novel-selected",task,item["candidate"],best["evaluation"],spec["novel"]["profile_shape"])
    evidence=None
    if row["status"]=="captured":
        metadata=read(bound(row["metadata"]))
        evidence=analyze(CandidateStore().load(item["candidate"]),metadata["shape"],item["plan"],
                         report=read(bound(best["evaluation"])),profile=Path(row["metadata"]["path"]).parent)
        target=folder/"profiles/novel-selected/lifecycle.json"
        save(target,evidence)
        row["lifecycle"]=ref(target)
    pmc=[]
    for name,baseline in (("parent",spec["novel"]["baseline"]),("selected",best["evaluation"])):
        work=folder/("novel-pmc-"+name)
        data=probe(bound(baseline),work)
        facts=None
        if data.get("worker") is not None and any(r["file"].endswith(".txt") for r in data["artifacts"]):
            target=work/"resources.json"
            bind_pmc(work/"result.json",target)
            facts=ref(target)
        pmc.append({"role":name,"probe":ref(work/"result.json"),"resources":facts,
                    "status":data["status"]})
    output={"status":"collected","protocol":ref(folder/"protocol.json"),"selected_key":best["key"],
            "parent":spec["novel"]["parent"],"candidate":best["candidate"],"profile":row,"pmc":pmc,
            "used_for_ablation":False,"normal_benchmark":False,"formal_performance_eligible":False}
    save(folder/"novel-followup.json",output)
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("folder",type=Path)
    args=cli.parse_args();print(json.dumps(followup(args.folder.resolve()),ensure_ascii=False))
