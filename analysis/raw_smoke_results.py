"""Read and verify the six feasibility cases. Single-pair results remain exploratory."""
import argparse
import csv
import json
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound, receipt


def summary(root):
    protocol = read(root / "protocol.json")
    for ref in protocol["code"]:
        bound(ref)
    spec = read(bound(protocol["audit"]))
    rows = []
    for task, origin, shapes in protocol["cases"]:
        baseline_path = root / task / "g0.json"
        if not baseline_path.exists():
            rows.extend(dict(task=task, shape=s, status="pending") for s in shapes)
            continue
        baseline = read(baseline_path)
        report = read(bound(baseline["evaluation"]))
        if (report["source_candidate_id"] != baseline["candidate"]
                or report["device"] != protocol["device"] or report["status"] != "provisional_pass"):
            raise ValueError("wrong baseline")
        if origin:
            delivery = read(bound(spec["study"]).parent / origin / "result.json")
            original = read(bound(delivery["baseline"]))
        else:
            from agent.matrix_sweep import frozen
            trial, _ = frozen(bound(spec["release"]), task)
            original = read(bound(read(bound(trial.plan))["starts"][task]["origin"]))
        generation = read(bound(original["generation"]))
        config = read(bound(generation["config"]))["model"]
        if original["candidate"] != baseline["candidate"]:
            raise ValueError("G0 origin mismatch")
        for shape in shapes:
            base, = [r for r in report["timing"]["shapes"] if r["shape_id"] == shape]
            row = dict(task=task, shape=shape, dims=base["values"], status="running",
                       evidence=str((root / task / shape / "result.json").resolve()),
                       g0_candidate=baseline["candidate"], g0_origin=origin or "frozen release original G0",
                       generation_run=generation["id"], generation_config=generation["config"],
                       generation_budget=[config["max_tokens"], config["thinking_token_budget"]],
                       g0_us=base["candidate"]["wall_group_mean_us"]["median_us"],
                       torch_us=base["reference"]["wall_group_mean_us"]["median_us"],
                       g0_vs_torch=base["wall_speedup"], checks=len(report["correctness"]["cases"]),
                       calls=0, input_tokens=0, output_tokens=0, request_seconds=0., turns=[])
            folder = root / task / shape
            for statepath in folder.glob("*/request-state.json"):
                state = read(statepath)
                for k in ("request", "response"):
                    if k+"_sha256" in state and receipt(statepath.with_name(k+".json"))["sha256"] != state[k+"_sha256"]:
                        raise ValueError("model evidence changed")
                request = read(statepath.with_name("request.json"))
                packet = json.loads(request["messages"][1]["content"])
                if packet["g0"] != Path(report["source_path"]).read_text() or packet["target"] != shape:
                    raise ValueError("wrong raw source or shape in model request")
                row["calls"] += 1
                row["input_tokens"] += state.get("usage", {}).get("prompt_tokens", 0)
                row["output_tokens"] += state.get("usage", {}).get("completion_tokens", 0)
                row["request_seconds"] += state.get("seconds", 0)
            if row["calls"] > protocol["max_calls_per_shape"]:
                raise ValueError("call budget exceeded")
            for f in sorted(folder.glob("*/turn.json")):
                rec = read(f)
                item = {k: rec[k] for k in ("phase", "hypothesis", "error", "metrics", "iqr") if k in rec}
                if "evaluation" in rec:
                    data = read(bound(rec["evaluation"]))
                    item["evaluation"] = rec["evaluation"]
                    item["correct"] = data["status"] == "provisional_pass"
                    if not item["correct"]:
                        item["failed_cases"] = [{k: c[k] for k in
                            ("shape_id", "case_id", "status", "max_abs_error", "bad_element_count") if k in c}
                            for c in data["correctness"]["cases"]
                            if c.get("status") not in ("provisional_pass", "passed")]
                if rec["phase"] == "timed":
                    data = read(bound(rec["evaluation"]))
                    pair = read(bound(rec["pair"]))
                    if (data["status"] != "provisional_pass" or data["device"] != protocol["device"]
                            or data["source_candidate_id"] != rec["candidate"]
                            or pair["device"] != protocol["device"]
                            or [r["source_candidate_id"] for r in pair["input_reports"]] !=
                            [baseline["candidate"], rec["candidate"]]):
                        raise ValueError("candidate/pair binding changed")
                    sample, = [s for s in data["timing"]["shapes"] if s["shape_id"] == shape]
                    item.update(us=sample["candidate"]["wall_group_mean_us"]["median_us"],
                                torch_us=sample["reference"]["wall_group_mean_us"]["median_us"],
                                vs_torch=sample["wall_speedup"], checks=len(data["correctness"]["cases"]))
                row["turns"].append(item)
            if (folder / "result.json").exists():
                result = read(folder / "result.json")
                if result["turns"] != [read(f) for f in sorted(folder.glob("*/turn.json"))]:
                    raise ValueError("incomplete result")
                row["status"] = "complete"
            row["request_seconds"] = round(row["request_seconds"], 2)
            rows.append(row)
    return dict(kind="feasibility_only", pci=protocol["device"]["pci_bus_id"], cases=rows)


def export_csv(result, output):
    fields = ("task", "shape", "dims", "status", "evidence", "g0_candidate", "g0_origin", "generation_run", "generation_budget", "pci",
              "g0_us", "g0_vs_torch", "candidate_us", "candidate_vs_g0", "candidate_vs_torch",
              "candidate_torch_us", "baseline_torch_us", "phases", "calls", "input_tokens",
              "output_tokens", "request_seconds")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in result["cases"]:
            item = {k: row[k] for k in fields if k in row}
            item.update(pci=result["pci"], dims="x".join(map(str, row.get("dims", []))),
                        baseline_torch_us=row.get("torch_us"),
                        phases="|".join(t["phase"] for t in row.get("turns", [])))
            valid = [t for t in row.get("turns", []) if t["phase"] == "timed"]
            if valid:
                best = max(valid, key=lambda t: t["metrics"]["wall_vs_g0"])
                item.update(candidate_us=best["us"], candidate_vs_g0=best["metrics"]["wall_vs_g0"],
                            candidate_vs_torch=best["vs_torch"], candidate_torch_us=best["torch_us"])
            writer.writerow(item)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--csv", type=Path)
    args = cli.parse_args()
    result = summary(args.root.resolve())
    if args.csv:
        export_csv(result, args.csv.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2))
