"""Audit unchanged handoff and paired raw-source receipts without loading a generated module."""
import argparse
import json
from collections import Counter
from pathlib import Path

from agent.generation import read
from agent.source_scoring import bound, receipt
from analysis.body_results import compare


def usage(root):
    counts = Counter()
    seconds = 0.
    for f in root.rglob("request-state.json"):
        row = read(f)
        for obj in ("request", "response"):
            if obj+"_sha256" in row and receipt(f.with_name(obj+".json"))["sha256"] != row[obj+"_sha256"]:
                raise ValueError("request evidence changed")
        counts["calls"] += 1
        counts[row["status"]] += 1
        seconds += row.get("seconds", 0.)
        values = row.get("usage", {})
        if not values and "response_sha256" in row:
            values = read(f.with_name("response.json")).get("usage", {})
        for k in ("completion_tokens", "prompt_tokens", "reasoning_tokens"):
            if isinstance(values.get(k), int):
                counts[k] += values[k]
            else:
                counts[k+"_missing"] += 1
    return dict(counts, request_seconds=round(seconds, 2))


def audit(root):
    proof = read(root / "check/verification.json")
    plan = read(bound(proof["audit"]))
    if read(root / "audit.json") != plan or len(plan["starts"]) != 15:
        raise ValueError("wrong study")
    checks = graphs = 0
    results = {}
    for name, row in plan["starts"].items():
        verified = read(root / "check" / name / "verified.json")
        report = read(bound(verified["evaluation"]))
        if (report["source_candidate_id"] != row["candidate"] or report["device"] != proof["device"]
                or report["source_hash"] != row["source_sha256"] or verified["graphs"] != row["graphs"]
                or report["status"] != "provisional_pass" or len(row["graphs"]) != 10):
            raise ValueError("changed G0: " + name)
        checks += len(report["correctness"]["cases"])
        graphs += len(row["graphs"])
        if name not in plan["panel"]:
            continue
        folder = root / "search" / name
        cost = usage(folder)
        if cost.get("calls", 0) > 5:
            raise ValueError("request overflow")
        phases = {str(f.parent.relative_to(folder)): read(f)["phase"]
                  for f in folder.glob("*/*/turn.json")}
        target = row["target"]
        item = dict(cost=cost, phases=phases, completed=False,
                    stopped=(folder / "stop.json").exists())
        results[name] = item
        graphs_by_id = {row["candidate"]: row["graphs"][target]}
        evaluations = {row["candidate"]: report}
        for f in [*folder.glob("*/*/turn.json"), *folder.glob("fixed-*/result.json")]:
            rec = read(f)
            if rec["phase"] == "timed":
                data = read(bound(rec["evaluation"]))
                if data["device"] != proof["device"] or data["status"] != "provisional_pass":
                    raise ValueError("invalid candidate")
                if data["source_candidate_id"] != rec["candidate"]:
                    raise ValueError("wrong candidate id")
                graphs_by_id[rec["candidate"]] = rec["graph"]
                evaluations[data["source_candidate_id"]] = data
        for request in folder.glob("*/*/request.json"):
            payload = json.loads(read(request)["messages"][1]["content"])
            if payload["g0"].encode() != Path(report["source_path"]).read_bytes():
                raise ValueError("prompt did not start from raw source")
            arm = request.parent.parent.name
            n = int(request.parent.name)
            if payload["round"] != n or len(payload["attempts"]) != n-1:
                raise ValueError("missing or mismatched history")
            for j, attempt in enumerate(payload["attempts"], 1):
                prev = read(folder / ("shared" if j == 1 else arm) / str(j) / "turn.json")
                expected = {k: prev[k] for k in ("action", "hypothesis", "body", "error") if k in prev}
                expected["status"] = prev["phase"]
                if arm == "A3" and "metrics" in prev:
                    expected["metrics"] = prev["metrics"]
                if attempt != expected:
                    raise ValueError("incorrect feedback or shared proposal")
        ids = dict(G0=row["candidate"])
        if (folder / "result.json").exists():
            result = read(folder / "result.json")
            ids = result["ids"]
            if ids["G0"] != row["candidate"]:
                raise ValueError("wrong start")
            statuses = {}
            for label, pair in result["pairs"].items():
                a, b = label.split("-vs-")
                if "comparison" in pair:
                    decision = compare(pair["comparison"], ids[a], ids[b], target,
                                       proof["device"]["pci_bus_id"])
                    if decision["status"] != pair["status"]:
                        raise ValueError("changed classification")
                elif pair["status"] != "same_graph" or graphs_by_id[ids[a]] != graphs_by_id[ids[b]]:
                    raise ValueError("missing pair or mismatched device graph")
                statuses[label] = pair["status"]
            win = phases["shared/1"] == "timed" and all(statuses[k] == "gain"
                                                       for k in ("R1-vs-A3", "B3-vs-A3"))
            if win != result["win"]:
                raise ValueError("changed win")
            item.update(completed=True, win=win, pairs=statuses)
        for label, cid in ids.items():
            sample, = [s for s in evaluations[cid]["timing"]["shapes"] if s["shape_id"] == target]
            item[label] = dict(wall_us=sample["candidate"]["wall_group_mean_us"]["median_us"],
                               reference_us=sample["reference"]["wall_group_mean_us"]["median_us"],
                               vs_torch=sample["wall_speedup"])
    return dict(checks=checks, graphs=graphs, pci=proof["device"]["pci_bus_id"], starts=results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(audit(cli.parse_args().root.resolve()), indent=2))
