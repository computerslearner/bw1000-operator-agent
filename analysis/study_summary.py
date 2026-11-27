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


def independent_results(folder, protocol):
    root = folder / "independent-baselines"
    path = root / "results.json"
    if not path.is_file():
        return {}
    matrix = record(path)
    freeze = verified(root / "freeze.json", matrix["freeze_sha256"])
    if freeze["study_sha256"] != digest(folder / "protocol.json") or matrix["expected"] != len(protocol["tasks"]):
        raise ValueError("independent baseline freeze differs from this study")
    tasks = {}
    for row in matrix["rows"]:
        key = row["task"]
        binding = freeze["tasks"][key]
        report = verified(row["report"], row["sha256"])
        if (key in tasks or report["task"] != key or report["candidate"] != binding["candidate"]
                or report["freeze_sha256"] != matrix["freeze_sha256"] or report["status"] != row["status"]):
            raise ValueError("independent evaluation differs from the frozen candidate")
        cases = [f"H{i}-{pattern}-{seed}" for i in range(1, len(binding["shapes"]) + 1)
                 for pattern in freeze["patterns"] for seed in (freeze["seeds"] if pattern == "uniform" else [0])]
        cases += [f"H{i}-uniform-{freeze['timing_seed']}-lifecycle" for i in range(1, len(binding["shapes"]) + 1)]
        expected = {(implementation, case) for implementation in ("native", "candidate") for case in cases}
        actual = {(check["implementation"], check["case_id"]) for check in report["checks"]}
        if expected != actual or len(expected) != len(report["checks"]):
            raise ValueError("missing or duplicate independent checks")
        valid = {name: all(c["status"] == "provisional_pass" for c in report["checks"]
                           if c["implementation"] == name) for name in ("candidate", "native")}
        if valid != report["valid"]:
            raise ValueError("incorrect independent correctness gate")
        ratios = {}
        for label in ("contract_reference", "native"):
            values = {sid: pairs[label]["wall_speedup"] for sid, pairs in report["shapes"].items() if label in pairs}
            expected_shapes = {f"H{i}" for i in range(1, len(binding["shapes"]) + 1)}
            eligible = valid["candidate"] and (label == "contract_reference" or valid["native"])
            if set(values) != (expected_shapes if eligible else set()):
                raise ValueError("independent timing coverage differs from its correctness gate")
            if values:
                worst = min(values, key=values.get)
                ratios[label] = {"geomean": geometric(list(values.values())), "worst_id": worst,
                                 "worst_shape": binding["shapes"][int(worst[1:]) - 1], "minimum": values[worst]}
        tasks[key] = {"status": report["status"], "valid": valid, "checks_per_implementation": len(cases),
                      "shapes": binding["shapes"], "ratios": ratios, "failures": row["failures"],
                      "native": report["native"], "report_sha256": row["sha256"]}
    return {"scope": freeze["scope"], "freeze_sha256": matrix["freeze_sha256"],
            "completed": len(tasks), "expected": matrix["expected"], "tasks": tasks}


def matrix_coverage(name, matrix, protocol):
    from itertools import product
    if name == "search":
        fields = ("task", "method", "seed", "liveness", "budget")
        dimensions = (protocol["spaces"], protocol["methods"], protocol["seeds"],
                      protocol["liveness"], protocol["budgets"])
    elif name == "feedback":
        fields = ("task", "repeat", "mode")
        dimensions = (protocol["tasks"], protocol["seeds"], protocol["feedback_modes"])
    else:
        fields = ("task",)
        dimensions = (protocol["tasks"],)
    ordered = list(product(*dimensions))
    expected = set(ordered)
    seen = set()
    if matrix.get("expected_cells", matrix.get("expected")) != len(expected):
        raise ValueError(f"{name} published denominator differs from registered design")
    for row in matrix["rows"]:
        identity = tuple(row[field] for field in fields)
        if identity not in expected or identity in seen:
            raise ValueError(f"duplicate or unregistered {name} cell: {identity}")
        seen.add(identity)
        if name == "search":
            attempts = min(row["budget"], len(protocol["spaces"][row["task"]]))
            if (row["attempts"] != attempts or row["exhausted"] != (attempts < row["budget"])
                    or not 0 <= row["failures"] <= attempts):
                raise ValueError(f"search budget accounting differs for {identity}")
    missing = [dict(zip(fields, key)) for key in ordered if key not in seen]
    return {"completed": len(seen), "expected": len(expected), "complete": not missing, "missing": missing}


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
            result[target] = {**matrix_coverage(name, data, protocol), "file": str(path), "sha256": digest(path)}
    result["independent_baselines"] = independent_results(folder, protocol)
    save(folder/"summary.json",result)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    result=summarize(cli.parse_args().study.resolve())
    print(json.dumps({k:v["normal_call_geomean_vs_pytorch"] for k,v in result["tasks"].items()},indent=2))
