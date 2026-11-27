"""Recompute BW1000 study results from checksum-bound raw reports."""
import argparse
import json
import math
from pathlib import Path

from runner.observation import digest
from runner.process import save
from optimization.thesis_study import plan, record


def geometric(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("expected positive complete timing ratios")
    return math.exp(sum(map(math.log, values)) / len(values))


def verified(path, checksum):
    path = Path(path)
    if digest(path) != checksum:
        raise ValueError("report checksum changed: "+str(path))
    return record(path)


def summarize(folder):
    protocol = plan(folder)
    result = {"protocol_sha256":digest(folder/"protocol.json"),"tasks":{},"qualifications":[],
              "holdout":[],"fragments":[],"search":{},"feedback":{}}
    for key in protocol["tasks"]:
        state = record(folder / (key+".baseline.json"))
        report = verified(state["evaluation"],state["evaluation_sha256"])
        ratios = {r["shape_id"]:r["reference"]["wall_group_mean_us"]["median_us"] /
                  r["candidate"]["wall_group_mean_us"]["median_us"] for r in report["timing"]["shapes"]}
        if len(ratios) != len(report["coverage"]) or report["status"]!="provisional_pass":
            raise ValueError("incomplete baseline")
        entry = {"source":state["candidate"],"report":state["evaluation"],"sha256":state["evaluation_sha256"],
                 "device":report["device"]["pci_bus_id"],"checks":len(report["correctness"]["cases"]),
                 "normal_call_geomean_vs_pytorch":geometric(list(ratios.values())),"per_shape":ratios}
        pair = folder/("library-pair-"+key)/"report.json"
        if pair.is_file():
            pair_data = record(pair)
            values = {k:r["wall_speedup"] for k,r in pair_data["shapes"].items()}
            if set(values) != set(ratios) or pair_data["candidate"] != state["candidate"]:
                raise ValueError("invalid library comparison")
            entry["library"] = {"name":pair_data["reference"],"per_shape":values,
                                "geomean":geometric(list(values.values())),"source_sha256":digest(pair)}
        result["tasks"][key] = entry

    file = folder/"qualification-results.json"
    for item in record(file) if file.exists() else []:
        report = verified(item["report"],item["sha256"])
        result["qualifications"].append({**item,"ratios":{r["label"]:r["summary"]["geomean_speedup"]
                                                         for r in report["runs"]}})
    file = folder/"holdout_results.json"
    for item in record(file) if file.exists() else []:
        r = verified(item["report"],item["sha256"])
        result["holdout"].append({**item,"candidate":r["source_candidate_id"],"cold_selection_seconds":r.get("cold_selection_seconds"),
                                 "ratio_to_reference":r.get("timing",{}).get("wall_speedup")})
    for shape in protocol["fragment"]:
        file = folder / ("fragment-" + "x".join(map(str,shape)) + ".json")
        if not file.exists():
            continue
        item = record(file)
        r = verified(item["report"],item["sha256"])
        result["fragments"].append({**item,"shape":r["shape"],"ratios":{k:m["wall_speedup"] for k,m in r["measurements"].items()}})

    dispatch = folder / "fragment-dispatch.json"
    if dispatch.exists():
        result["fragment_dispatch"] = []
        for row in record(dispatch)["rows"]:
            receipt = row["report"]
            report = verified(receipt["path"], receipt["sha256"])
            if report["shape"] != row["shape"] or report["status"] != row["status"]:
                raise ValueError("fragment dispatch report identity changed")
            result["fragment_dispatch"].append({**row,"allocator":report.get("allocator",{}),
                "ratios":{k:v["wall_speedup"] for k,v in report["measurements"].items()}})
    for name, target in [("search","search"),("feedback","feedback"),("generation","generation")]:
        path = folder/(name+"_matrix.json")
        if path.exists():
            data = record(path)
            result[target] = {"completed":len(data["rows"]),"expected":data.get("expected_cells",data.get("expected")),
                              "file":str(path),"sha256":digest(path)}
    save(folder/"summary.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    result=summarize(cli.parse_args().study.resolve())
    print(json.dumps({k:v["normal_call_geomean_vs_pytorch"] for k,v in result["tasks"].items()},indent=2))
