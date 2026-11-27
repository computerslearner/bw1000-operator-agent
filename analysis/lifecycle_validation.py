"""Check source lifetime estimates against compiled BW1000 graphs and measured choices."""
import argparse
import random
import time
from pathlib import Path

from agent import source_scoring
from analysis.study_summary import verified
from analysis.device_resources import describe
from analysis.fusion_liveness import features
from optimization.candidates import CandidateStore
from optimization.fusion_search import TASKS, materialize
from optimization.jobs import device_slot
from optimization.thesis_study import plan, record
from runner.observation import digest
from runner.process import save


def validate(folder):
    spec = plan(folder)
    store = CandidateStore()
    queue = [(key, strategy) for key, strategies in TASKS.items() for strategy in strategies]
    random.Random(spec["seeds"][0]).shuffle(queue)
    measurements = {}
    for key, strategy in queue:
        base = record(folder / (key + ".baseline.json"))
        original = verified(base["evaluation"], base["evaluation_sha256"])
        parent = store.load(base["candidate"], task_key=key, task_hash=original["task_hash"])
        tile = [16, 16, 16] if key == "matmul_bias_silu_v1" else None
        variant = {"strategy":strategy,"tile":tile,**base["plan"]}
        if variant not in spec["spaces"][key]:
            raise ValueError("variant absent from frozen study")
        candidate = materialize(store, key, parent, variant)
        work = folder / "lifecycle" / key / strategy
        work.mkdir(parents=True, exist_ok=True)
        state = {"spec": {"baseline":{"path":base["evaluation"],"sha256":base["evaluation_sha256"]},
                          "limits":{"wall":900}}, "started":time.time()}
        args = ["--task",key,"--candidate-id",candidate.id,"--scope","all",
                "--block",str(variant["block"]),"--threads",str(variant["threads"])]
        with device_slot(wait_seconds=900) as slot:
            path, report = source_scoring.stage(state,work,"evaluate","runner.evaluate",args,[candidate.id],slot)
        binding = {"variant":variant,"candidate":candidate.id,"evaluation":source_scoring.receipt(path),
                   "status":report["status"], "estimator_sha256":digest(Path(__file__).with_name("fusion_liveness.py"))}
        if report["status"] != "provisional_pass":
            save(work/"validation.json",binding)
            measurements.setdefault(key,{})[strategy] = binding
            continue
        compiled = describe(report)
        evidence = {}
        for row in report["timing"]["shapes"]:
            shape = [row["M"],row["N"]]
            if tile:
                shape.append(row["K"])
            graph = compiled["shapes"]["x".join(map(str,shape))]
            model = features(key,shape,strategy,tile=tile,threads=variant["threads"])
            evidence[row["shape_id"]] = {
                "shape":shape,"logical":model,"compiled":graph,
                "launch_count_matches": model["kernel_launches"] == graph["launch_count"],
                "workspace_peak_matches": model["peak_bytes"].get("global_temporary",0) == graph["first_to_last_use_peak_bytes"],
                "wall_us":row["candidate"]["wall_group_mean_us"]["median_us"],
            }
        binding.update(shapes=evidence,package_sha256=compiled["package_sha256"],
                       source_manifest_sha256=compiled["manifest_sha256"],source_files=compiled["files"])
        save(work/"validation.json",binding)
        measurements.setdefault(key,{})[strategy] = binding
        print(key,strategy,report["status"],flush=True)

    summary = {}
    for key, variants in measurements.items():
        rows = {}
        ref = variants[TASKS[key][0]]
        for sid in ref.get("shapes",{}):
            times = {name: item["shapes"][sid]["wall_us"] for name,item in variants.items() if sid in item.get("shapes",{})}
            rows[sid] = {"measured_wall_us":times,"fastest_observed":min(times,key=times.get),
                         "all_structures_measured":len(times)==len(TASKS[key])}
        summary[key] = {"shapes":rows,"variants": {
            name: {"status":v["status"], "validation":source_scoring.receipt(folder/"lifecycle"/key/name/"validation.json")}
            for name,v in variants.items()}}
    save(folder/"lifecycle_validation.json",{"protocol_sha256":digest(folder/"protocol.json"),"tasks":summary,
         "scope":"independent development timings of matched source templates; per-shape rankings require paired confirmation"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    folder = cli.parse_args().study.resolve()
    with device_slot(folder/".lifecycle.lock"):
        validate(folder)
