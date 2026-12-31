"""A/A stability diagnostic for Q07. Keep the public protocol, counts and device binary fixed."""
from __future__ import annotations

from pathlib import Path
from statistics import median, quantiles
from types import SimpleNamespace

from agent.hip_forge_generation import save
from agent.hip_forge_protocol import cohort
from agent.hip_forge_runtime import read, require, sha
from analysis.hip_forge_evidence import device, origin, raw_timings
from optimization.hip_forge_gates import LABELS, NOISE, measure, replay
from optimization.hip_live_runner import admit_bw1000_compute_card
from optimization.jobs import device_slot
from runner.contract import ROOT
from scripts.hip_forge import CPU, deployment

TASK = "reduce_sum_v1"
AFFINITY = (25, 121, 121, 25)
SHAPES = ("M02", "M03", "L02", "L04")


def placement_record(placement):
    require(placement["card"] == 5 and CPU[5] == AFFINITY[0], "wrong diagnostic placement")
    node = int((Path("/sys/bus/pci/devices") / placement["pci"] / "numa_node").read_text().strip())
    cpus = {}
    for cpu in set(AFFINITY):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        nodes = list(path.glob("node[0-9]*"))
        require(len(nodes) == 1, "ambiguous CPU locality")
        cpus[str(cpu)] = int(nodes[0].name[4:])
    require(node == cpus["121"] and node != cpus["25"], "unexpected NUMA topology")
    return {"node": node, "cpu_nodes": cpus, "order": list(AFFINITY)}


def relative_iqr(values):
    q1, mid, q3 = quantiles(values, n=4, method="inclusive")
    return (q3 - q1) / mid


def summarize_positions(items):
    require([r["cpu"] for r in items] == list(AFFINITY), "incorrect counterbalancing")
    by_cpu = {}
    for cpu in sorted(set(AFFINITY)):
        rows = [r for r in items if r["cpu"] == cpu]
        data = {}
        for sid in SHAPES:
            values = [r["shapes"][sid] for r in rows]
            walls = [x for v in values for x in v["wall"]]
            events = [x for v in values for x in v["event"]]
            require(len(walls) == len(events) == 4 * len(LABELS), "partial side coverage")
            data[sid] = {"sides": len(walls), "above_4pct": sum(x > NOISE for x in walls),
                         "wall_iqr": median(walls), "event_iqr": median(events),
                         "control_drift": [v["aa_drift"] for v in values],
                         "unstable_positions": sum(v["status"] != "flat" for v in values)}
        by_cpu[str(cpu)] = data
    return by_cpu


def verify_positions(folder, receipt, placement):
    samples = []
    seen = set()
    for i, cpu in enumerate(AFFINITY):
        step = folder / str(i)
        device(step / "device-selection.json", placement)
        pair = read(step / "pair.json")
        require(pair == {"ids": sorted(SHAPES), "left": receipt, "right": receipt, "cpu": cpu,
                         "pci": placement["pci"]}, "not an identical A/A control")
        assessment = replay(step)
        shapes = {k: {"wall": [], "event": [], "aa_drift": v["aa_drift"], "status": v["status"]}
                  for k, v in assessment["shapes"].items()}
        windows = []
        for label in LABELS:
            link = read(step / (label + ".json"))
            report = Path(link["report"]["path"])
            raw = read(report)
            require(raw["run_id"] not in seen and raw["cpu_affinity"] == [cpu] and
                    report.resolve().is_relative_to(ROOT / "reports/comparisons"), "mismatched process")
            raw_timings(raw, report.parent)
            seen.add(raw["run_id"])
            windows.append(link["report"]["sha256"])
            for row in raw["timing"]["shapes"]:
                sid = row["shape_id"]
                for role in ("reference", "candidate"):
                    for key, metric in (("wall", "wall_group_mean_us"), ("event", "event_single_us")):
                        value = relative_iqr(row[role][metric]["samples_us"])
                        if key == "wall":
                            expected = link["summary"]["shapes"][sid][role]["relative_iqr"]
                            require(abs(expected - value) < 1e-12, "inconsistent IQR")
                        shapes[sid][key].append(value)
        samples.append({"cpu": cpu, "shapes": shapes, "reports": windows})
    return {"positions": samples, "summary": summarize_positions(samples), "windows": len(seen)}


def run(folder):
    """Independent diagnostic only, never used to score a source or choose an experiment winner."""
    commit, _ = deployment(ROOT)
    placement = cohort()["tasks"][TASK]
    folder = folder.resolve()
    require(folder.is_relative_to(ROOT.parent / "observations/q07-checks"), "foreign observation path")
    src = ROOT.parent / "observations/q07/reduce_sum_v1-d0-origin"
    summary = origin(src)
    receipt = read(src / "origin.json")["initial_receipt"]
    require(summary["origin"] == "C0" and summary["initial"] == receipt["report_sha256"]
            and summary["commit"] == commit and receipt["pci"] == placement["pci"], "invalid starting point")
    folder.mkdir(parents=True, exist_ok=False)
    topology = placement_record(placement)
    save(folder / "topology.json", topology)
    proof = folder / "device-selection.json"
    card, bound = admit_bw1000_compute_card(proof, preferred_card=placement["card"], samples=5)
    device(proof, placement)
    bound["HLK_FORBID_CTYPE_FALLBACK"] = "1"
    lock = ROOT.parent.parent / (".card-" + placement["pci"].replace(":", "_") + ".lock")
    with device_slot(lock):
        for i, cpu in enumerate(AFFINITY):
            engine = SimpleNamespace(evaluator=SimpleNamespace(bound_pci=placement["pci"], timeout_seconds=300),
                                     cpu_affinity=[cpu], selected_card=card, bound_env=bound)
            measure(engine, receipt, receipt, SHAPES, folder / str(i))
    result = {"commit": commit, "placement": topology, "pci": placement["pci"], "candidate": receipt["candidate_id"],
              "anchor": receipt["report_sha256"], "decides_gate": False, "writeback": False,
              "formal_performance_eligible": False, "requests": 0, **verify_positions(folder, receipt, placement)}
    save(folder / "summary.json", result)
    return result
