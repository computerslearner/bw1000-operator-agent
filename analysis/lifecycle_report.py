"""Audit P3 observations and summarize ranking errors without promoting hypotheses."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from analysis.lifecycle_evidence import analyze
from analysis.lifecycle_models import get_model
from optimization.candidates import CandidateStore
from optimization.lifecycle_study import bound,read,ref
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def bind_profiles(folder):
    spec=read(folder/"protocol.json")
    captured=read(folder/"profile-results.json")
    rows=[]
    for row in captured["rows"]:
        if row.get("status")!="captured":continue
        metadata=read(bound(row["metadata"]))
        baseline_path=Path(metadata["baseline_report"])
        baseline=read(baseline_path)
        if digest(baseline_path)!=metadata["baseline_sha256"]:raise ValueError("profile baseline changed")
        candidate=CandidateStore().load(row["candidate"])
        plan={**baseline["plan"],"strategy":"source","tile":None}
        task=spec["tasks"][row["task"]]
        model=get_model(row["task"])
        for item in task["items"]:
            if all(item["plan"][k]==baseline["plan"][k] for k in baseline["plan"]) and model.matches(candidate,item["plan"]):
                plan=item["plan"];break
        value=analyze(candidate,metadata["shape"],plan,report=baseline,profile=Path(row["metadata"]["path"]).parent)
        target=folder/"profiles"/row["label"]/"lifecycle.json"
        save(target,value)
        rows.append({"label":row["label"],"candidate":candidate.id,"evidence":ref(target),
                     "static_available":value["static_model"] is not None,
                     "launch_count_matches":value.get("profile_launch_count_matches")})
    save(folder/"profile-evidence.json",{"protocol":ref(folder/"protocol.json"),"rows":rows})
    return rows


def ranking_diagnostics(spec,pool,replayed):
    import numpy as np
    from optimization.lifecycle_search import choose
    cases=[];ties=[];contexts=[];seen=set()
    for trial in replayed["rows"]:
        identity=(trial["task"],trial["mode"],trial["seed"])
        if identity in seen:continue
        seen.add(identity)
        task,mode,seed=identity;items=spec["tasks"][task]["items"];lookup={r["key"]:r for r in items}
        history=trial["history"][:3]
        if len(history)!=3 or any(r.get("wall_us") is None for r in history):continue
        full=np.array([r["vectors"][mode] for r in items],dtype=float)
        center=full.mean(axis=0);scale=full.std(axis=0);scale[scale<1e-12]=1
        x=np.array([(lookup[r["key"]]["vectors"][mode]-center)/scale for r in history])
        y=np.log([r["wall_us"] for r in history])
        weights=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(y-y.mean()))
        visited={r["key"] for r in history}
        scores={r["key"]:float(((r["vectors"][mode]-center)/scale)@weights) for r in items if r["key"] not in visited}
        next_key=min(scores,key=lambda k:(scores[k],k))
        if choose(items,history,mode,seed)["key"]!=next_key:raise ValueError("shadow ranking differs from frozen selector")
        contexts.append({"task":task,"mode":mode,"seed":seed,"observed_keys":sorted(visited),"next_key":next_key})
        keys=sorted(scores)
        for i,a in enumerate(keys):
            for b in keys[i+1:]:
                first,second=pool["tasks"][task][a],pool["tasks"][task][b]
                if first["wall_us"] is None or second["wall_us"] is None:continue
                ratio=max(first["wall_us"],second["wall_us"])/min(first["wall_us"],second["wall_us"])
                if ratio<=1.10:continue
                entry={"task":task,"mode":mode,"seed":seed,"a":a,"b":b,"observed_us":[first["wall_us"],second["wall_us"]],
                       "predicted_log_scores":[scores[a],scores[b]],"observed_ratio":ratio}
                if abs(scores[a]-scores[b])<1e-10:ties.append(entry)
                elif (scores[a]-scores[b])*(first["wall_us"]-second["wall_us"])<0:cases.append(entry)
    return {"scope":"post-hoc ordering audit after three observed candidates; future outcomes are used only to audit, never by the selector",
            "descriptive_margin":1.10,"contexts":contexts,"wrong_order_count":len(cases),"wrong_order_examples":cases[:50],
            "unresolved_tie_count":len(ties),"unresolved_tie_examples":ties[:50],"formal_significance":False}


def process_costs(folder,*,additional_roots=()):
    folder=folder.resolve()
    roots={folder,*(Path(p).resolve() for p in additional_roots)}
    paths=sorted({p for root in roots for p in root.rglob("process.json")},
                 key=lambda p:(len(p.parts),str(p)))
    included=[];groups={};excluded=0;unknown=[]
    for path in paths:
        if any(parent.parent in path.parents for parent in included):
            excluded+=1
            continue
        included.append(path)
        row=read(path);seconds=row.get("seconds")
        try:group_name=path.relative_to(folder).parts[0]
        except ValueError:group_name="baseline_preparation"
        group=groups.setdefault(group_name,
                               {"process_seconds":0.0,"receipts":0,"failed_processes":0})
        group["receipts"]+=1
        group["failed_processes"]+=row.get("status")!="passed"
        if not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<0:
            unknown.append(ref(path))
        else:
            group["process_seconds"]+=seconds
    return {"scope":"P3 work and new baseline preparation; sum of outer process durations, including failures; not GPU time or study elapsed time",
            "excluded_costs":["inherited P2 model/source preparation","unreceipted orchestration, queue waits and manual development"],
            "total_process_seconds":sum(g["process_seconds"] for g in groups.values()),
            "receipt_count":len(included),"nested_receipts_excluded":excluded,"groups":groups,
            "unknown_duration_receipts":unknown,"receipts":[ref(p) for p in included]}


def audit(folder):
    spec=read(folder/"protocol.json")
    summary=read(folder/"summary.json")
    if summary["status"]!="completed":raise ValueError("P3 has not completed")
    profiles=bind_profiles(folder)
    pool=read(folder/"pool-results.json")
    independent=read(folder/"independent-results.json")
    novel=read(folder/"novel-results.json")
    replay=read(folder/"replay-results.json")
    if not pool["complete"] or not independent["complete"] or not novel["complete"]:
        raise ValueError("P3 result matrix incomplete")
    paths=[bound(row["measurement"]) for group in pool["tasks"].values() for row in group.values()]
    paths += [bound(row["measurement"]) for h in independent["histories"].values() for row in h]
    paths += [folder/"novel"/row["key"]/"measurement.json" for row in novel["rows"]]
    checks=0;timed=0;raw_rows=0;process_seconds=0;unknown_costs=0;failures=[];validated=[]
    for path in paths:
        row=read(path)
        process_seconds+=row["process_seconds"]
        unknown_costs+=not row["process_cost_known"]
        if row["status"]!="provisional_pass":
            failures.append({"measurement":ref(path),"error":row.get("error"),"status":row["status"]})
            continue
        report=read(bound(row["evaluation"]))
        if report["device"]["pci_bus_id"]!=spec["device_pci_bus_id"]:
            raise ValueError("measurement used another physical device")
        if report["source_candidate_id"]!=row["candidate"] or report["plan"]!={k:row["plan"][k] for k in ("block","threads")}:
            raise ValueError("actual source or plan differs from its frozen candidate")
        correctness=report["correctness"]["cases"]
        if any(c["status"]!="provisional_pass" for c in correctness):raise ValueError("invalid correctness status")
        checks+=len(correctness)
        timed+=len(report["timing"]["shapes"])
        csv=Path(row["evaluation"]["path"]).parent/"raw_timing.csv"
        raw_rows+=sum(1 for _ in csv.open())-1
        validated.append({"measurement":ref(path),"candidate":row["candidate"],"plan":row["plan"],"wall_us":row["wall_us"]})
    group_rows=[]
    for row in independent["rows"]:
        group_rows.append({k:row[k] for k in ("task","mode","seed","actual_attempts","failures")} |
            {"best_key":row["best"]["key"] if row["best"] else None,"best_us":row["best"]["wall_us"] if row["best"] else None})
    initial={}
    for task in spec["tasks"]:
        starts=[[r["key"] for r in independent["histories"][task+"/"+mode]][:3]
                for mode in spec["settings"]["modes"]]
        initial[task]=all(row==starts[0] for row in starts)
    if not all(initial.values()):raise ValueError("initial candidate design differed between ablations")
    calibration=read(folder/"analysis-diagnostics.json")["calibration"]
    errors={key:sum(r[key]["absolute_error"]!=0 for r in calibration)
            for key in ("launch_count","workspace_use_peak","reserved_workspace")}
    hypothetical=replay["rows"]
    ranking=ranking_diagnostics(spec,pool,replay)
    save(folder/"ranking-diagnostics.json",ranking)
    novel_rows=[]
    for row in novel["rows"]:
        item={"tile":int(row["key"]),"status":row["status"],"candidate":row["candidate"],"wall_us":row["wall_us"]}
        if row.get("analysis"):
            shapes=read(bound(row["analysis"]))["shapes"]
            largest=next(r for r in shapes if r["shape"]==read(bound(spec["novel"]["parent_analysis"]))["shape"])
            item["largest_shape_grid_blocks"]=largest["compiled_graph"]["launches"][0]["total_blocks"]
            item["declared_fragment_bytes"]=sum(r["bytes"] for r in largest["source_lexical"]["lifetimes"] if r["storage"]=="fragment" and r["bytes"] is not None)
            item["static_registered_model_available"]=largest["static_model"] is not None
        novel_rows.append(item)
    pmc=[]
    for name in ("standalone-pmc","standalone-pmc-worker-retry"):
        target=folder/name/"result.json"
        if target.exists():pmc.append({"result":ref(target),"status":"worker_failed" if read(target).get("worker") is None else read(target)["status"],
                                     "worker_verified":read(target).get("worker") is not None,"artifacts":len(read(target)["artifacts"])})
    baseline_roots=[ROOT/"results/source_generation"/read(p)["id"] for p in folder.glob("*.baseline.json")]
    costs=process_costs(folder,additional_roots=baseline_roots)
    save(folder/"process-costs.json",costs)
    result={"phase":"P3","status":"development_validation_completed","protocol":ref(folder/"protocol.json"),
        "device_pci_bus_id":spec["device_pci_bus_id"],"source_commit":__import__("subprocess").check_output(["git","rev-parse","HEAD"]).decode().strip(),
        "model_calls":0,"pool_attempts":sum(map(len,pool["tasks"].values())),"independent_attempts":independent["physical_attempts"],
        "replay_rows":len(hypothetical),"novel_candidates":novel_rows,"validated_measurements":len(validated),
        "correctness_checks":checks,"timed_shapes":timed,"raw_timing_rows":raw_rows,"failed_measurements":failures,
        "known_matrix_process_seconds":process_seconds,"unknown_matrix_process_costs":unknown_costs,
        "all_process_costs":ref(folder/"process-costs.json"),
        "known_total_process_seconds":costs["total_process_seconds"],
        "unknown_total_duration_receipts":len(costs["unknown_duration_receipts"]),
        "independent_best":group_rows,"initial_design_matched":initial,"calibrated_shape_candidate_pairs":len(calibration),
        "calibration_mismatches":errors,"ranking_diagnostics":ref(folder/"ranking-diagnostics.json"),
        "wrong_order_count":ranking["wrong_order_count"],"unresolved_tie_count":ranking["unresolved_tie_count"],
        "replay_missed_best_cases":sum(r["missed_pool_best"] for r in hypothetical),
        "profile_evidence":profiles,"pmc_probes":pmc,
        "pmc_resource_fields":ref(folder/"pmc-resource-fields.json") if (folder/"pmc-resource-fields.json").exists() else None,
        "novel_followup":ref(folder/"novel-followup.json") if (folder/"novel-followup.json").exists() else None,
        "independent_cache_scope":"fresh timings with device-package export cache warmed by the common pool",
        "feature_fields":{"base":["logical_read_write_MB","launch_count","log1p_tail_work_items"],
                          "logical":["workspace_payload_peak_KiB","sum_of_shared_and_fragment_peaks_KiB"],
                          "layered":["workspace_payload_peak_KiB","shared_payload_peak_KiB","fragment_payload_peak_KiB","block_payload_KiB_stages"]},
        "workspace_size_meaning":"declared tensor payloads; allocator bins, cache reservation and driver allocation are not measured","novel_recommended_tile":novel["recommended_tile"],
        "novel_screen":novel["screen"],"promoted":False,"formal_performance_eligible":False,
        "limitations":["Static logical payloads do not establish physical registers, HBM traffic or occupancy.",
            "Replay reuses one table; its cumulative costs are hypothetical and separate from independent physical trials.",
            "Independent trials use one seed per task and mode and remain sensitive to shared-device variation.",
            "The new-source comparison starts from the slow P2 model implementation; native strong-baseline and formal acceptance are separate.",
            "No hardware field is filled from an unverified PMC table."]}
    save(folder/"audit-results.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--profiles-only",action="store_true")
    args=cli.parse_args();folder=args.folder.resolve()
    result=bind_profiles(folder) if args.profiles_only else audit(folder)
    print(json.dumps(result,ensure_ascii=False))
