"""Rank recurring first-draft regressions from a frozen, paired source-campaign study."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from agent.backend import comparison_summary
from agent.source_campaign import location
from agent.source_history import fingerprint, verified
from agent.source_scoring import noise_gate
from runner.contract import ROOT
from runner.observation import evidence_path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one_shape(report, target):
    rows = report["timing"]["shapes"]
    require(len(rows) == 1 and rows[0]["shape_id"] == target["shape_id"]
            and rows[0]["shape"] == target["values"], "timing geometry differs")
    return comparison_summary({**report, "full_shape_ids": [target["shape_id"]]})


def select_graphs(observations):
    groups = defaultdict(list)
    for item in observations:
        groups[(item["conditions"], item["graph"])].append(item)
    eligible = []
    for (conditions, graph), rows in groups.items():
        seeds = {r["seed"] for r in rows}
        if len(seeds) >= 2 and all(r["regression"] for r in rows):
            eligible.append(dict(graph=graph, conditions=conditions, calls=rows[0]["calls"],
                                 campaigns=len(rows), seeds=sorted(seeds),
                                 reference_us=[r["reference_us"] for r in rows],
                                 candidate_us=[r["candidate_us"] for r in rows],
                                 screens=[r["screen"] for r in rows]))
    return sorted(eligible, key=lambda r: (-r["campaigns"], -len(r["seeds"]), r["graph"], r["conditions"]))


def collect(release, study, baseline, target, pci):
    manifest = json.loads(Path(release).read_bytes())["files"]

    def sealed(path, expected=None):
        path = evidence_path(path).resolve()
        key = str(path.relative_to(ROOT))
        if expected is None:
            require(key in manifest, "unbound release member: " + key)
            expected = manifest[key]
        elif key in manifest:
            require(manifest[key] == expected, "release and receipt hashes differ: " + key)
        # A sealed parent may reference a cache alias of a byte-identical device package.
        return verified(path, expected)

    index = sealed(study)
    base = sealed(baseline)
    require(base["device"]["pci_bus_id"] == pci, "baseline PCI differs")
    seen_ids, seen_receipts = set(), set()
    records, skipped = [], []
    for summary in index["campaigns"]:
        cid = summary["id"]
        require(cid not in seen_ids, "duplicate campaign in study")
        seen_ids.add(cid)
        folder = location(cid)
        state = sealed(folder/"campaign.json")
        spec = state["spec"]
        scope = spec["target_shape"]
        require(state["status"] == "stopped" and state["baseline"] == base["source_candidate_id"]
                and state["task"] == base["task_key"] and scope["shape_id"] == target
                and sealed(spec["baseline"]["path"], spec["baseline"]["sha256"]) == base,
                "incompatible campaign, baseline or target")
        turn = state["turns"][0] if state["turns"] else {}
        item = turn.get("action") or {}
        pairs = item.get("pair_operations", {})
        if turn.get("number") != 1 or not pairs.get("screen"):
            skipped.append(cid)
            continue
        screen_ref = pairs["screen"]
        require(screen_ref["sha256"] not in seen_receipts, "duplicate screen receipt")
        seen_receipts.add(screen_ref["sha256"])
        screen = sealed(screen_ref["path"], screen_ref["sha256"])
        aa_ref = state["calibration"]["evidence"]
        aa = sealed(aa_ref["path"], aa_ref["sha256"])
        change = sealed(folder/"1/device-change.json")
        require(change["target_scope"]["matches"] and change["target_scope"]["target"] == scope,
                "unscoped screen")
        owners = [state["baseline"], item["child"]]
        packages = []
        for owner, field, ev in zip(owners, ("comparison_package","child_package"), screen["input_reports"], strict=True):
            receipt = change[field]
            pkg = sealed(receipt["path"], receipt["sha256"])
            evaluation = sealed(ev["path"], ev["sha256"])
            require(screen["device_packages"][owner] == receipt["sha256"]
                    and ev["source_candidate_id"] == evaluation["source_candidate_id"] == owner
                    and evaluation["source_manifest_sha256"] == pkg["manifest"]
                    and evaluation["status"] == "provisional_pass" and evaluation["scope_selection"] == "all",
                    "candidate evaluation or package mismatch")
            packages.append(pkg)
        keys = ("task_key", "numeric_profile", "task_hash", "environment_id", "timing_protocol_id",
                "runner_hash", "runtime", "toolchain", "cpu_affinity", "scoring_image", "scorer_memory",
                "launch_binding", "tolerance_record", "primary_metric", "timing_backend", "execution_backend")
        require(all(aa[k] == screen[k] for k in keys)
                and all(r["device"]["pci_bus_id"] == r["device_before"]["pci_bus_id"] ==
                        r["device_after"]["pci_bus_id"] == pci for r in (aa,screen))
                and aa["inputs"]["manifest_sha256"] == screen["inputs"]["manifest_sha256"] == base["inputs"]["manifest_sha256"]
                and aa["input_reports"] == [screen["input_reports"][0]]*2
                and screen["input_reports"][0]["sha256"] == spec["baseline"]["sha256"]
                and screen["plans"] == [p["plan"] for p in packages]
                and aa["plans"] == [packages[0]["plan"]]*2, "timing controls differ")
        policy = verified(evidence_path(spec["config"]["path"]), spec["config"]["sha256"])["protocol"]
        calibration = noise_gate(one_shape(aa,scope), policy)
        measured = one_shape(screen,scope)
        row = measured["shapes"][target]
        case = packages[1]["cases"][scope["key"]]
        conditions = dict(fields={k:screen[k] for k in keys}, pci=pci, scope=scope,
                          baseline=state["baseline"], inputs=screen["inputs"]["manifest_sha256"],
                          parent_graph=fingerprint(packages[0]["cases"][scope["key"]]), plans=screen["plans"], policy=policy)
        records.append(dict(campaign=cid,seed=spec["model_seed"],graph=fingerprint(case),
            conditions=fingerprint(conditions),calls=case["graph"]["calls"],screen=screen_ref["sha256"],
            reference_us=row["reference"]["median_us"],candidate_us=row["candidate"]["median_us"],
            regression=calibration["stable"] and measured["max_relative_iqr"] <= policy["max_relative_iqr"]
                       and row["speedup"] < 1/(1+calibration["min_gain"])))
    return dict(task=base["task_key"],pci=pci,target=target,baseline=base["source_candidate_id"],
                campaigns=len(seen_ids),skipped=skipped,observations=records,ranked=select_graphs(records))


def focus(result):
    if not result["ranked"]:
        return ""
    group = result["ranked"][0]
    return ("同父版、同物理卡的历史首稿中，%d/%d 个试次（%d 个种子）生成同一目标设备图 %s。"
            "实际发射 %s。完整调用父版 %.3f–%.3f µs，该图 %.3f–%.3f µs，逐次超过相应退化门槛。"
            "请根据该观测选择可证伪的实现变化或停止；相同网格仍可产生不同指令。"
            % (group["campaigns"],result["campaigns"],len(group["seeds"]),group["graph"][:16],
               json.dumps([{k:c[k] for k in ("grid","block","shared")} for c in group["calls"]],separators=(",",":")),
               min(group["reference_us"]),max(group["reference_us"]),min(group["candidate_us"]),max(group["candidate_us"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release","study","baseline","target","pci"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--format",choices=("json","focus"),default="json")
    args = parser.parse_args()
    result = collect(args.release,args.study,args.baseline,args.target,args.pci)
    print(focus(result) if args.format=="focus" else json.dumps(result,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
