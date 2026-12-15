"""Two-query retrospective decision experiment on immutable ReduceSum measurements."""
import argparse
import itertools
from pathlib import Path
from statistics import median
import time

from agent.backend import comparison_summary
from agent.reduce_planner import choose
from agent.reduce_search import check_baseline, read
from agent.source_scoring import bound, receipt
from analysis.reduce_resources import compiled_resources
from optimization.device_worker import CACHE
from optimization.reduce_schedule import decode
from optimization.shape_gates import assess_windows
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save

SYSTEM = """为 BW1000 Wave64 上的 FP16 输入 FP32 累加 ReduceSum 选择下一次试验。
预算共两次。只选 available 之一，目标是尽早获得正确且稳定的完整调用加速。
kernel_us 来自单独的 Profile，不能与 wall_us 相减。静态资源不能当作实测占用率。
输出 choice、evidence（一个目标编号）和 reason（一句预测，指出什么结果能推翻它）。"""
LAYOUTS = {"mirror": "128线程，双向共享，跨 Wave 合并后做 Wave 内归约",
           "half": "128线程，高半写共享，低半读回合并",
           "fold": "64线程，两组局部累加，寄存器合并，保留相同加法顺序"}
CONFIG = ROOT/"configs/source_optimization.json"


def historical(folder):
    """Validate package identity, the unchanged target and all original pair reports."""
    plan = read(folder/"plan.json")
    start = read(bound(plan["start"]))
    base, pkg = check_baseline(start)
    history = read(folder/"result.json")["history"]
    key = "2048x8192"
    device = base["device"]
    parent = plan["parent"]
    profile = read(bound(plan["profiles"]["L04"]))
    if (profile["device"] != device or profile["source_candidate_id"] != start["candidate"]
            or profile["shape"] != [2048, 8192] or profile["shape_id"] != "L04"):
        raise ValueError("profile mismatch")
    props = read(ROOT/"hardware/hardware.json")["hip_properties"]
    resources = compiled_resources(pkg["cases"][key], props)
    target = plan["facts"]["L04"]
    if target["shape"] != [2048, 8192] or props["pci_bus_id"] != device["pci_bus_id"]:
        raise ValueError("wrong experiment")
    table = {}
    for i, event in enumerate(history, 1):
        path = folder/str(i)
        layout, _ = decode(event["mapping"]["L04"])
        graph = read(path/"changes.json")
        c = event["candidate"]
        trial = read(path/"paired/windows.json")
        if (trial["base"] != parent or trial["child"] != c or event["status"] != "measured"
                or graph["candidate"] != c or graph["wide"]["L04"] != event["mapping"]["L04"]):
            raise ValueError("incompatible decision")
        child = read(bound(graph["package"]))["cases"][key]
        static = compiled_resources(child, props)
        if static != event["compiled"]["L04"]:
            raise ValueError("compiled evidence changed")
        for run in trial["runs"]:
            r = read(bound(run["report"]))
            control = run["label"].startswith("control")
            if (r["device"] != device or r["inputs"] != base["inputs"] or r["cpu_affinity"] != [16]
                    or r["task_hash"] != base["task_hash"] or r["launch_binding"] != base["launch_binding"]
                    or r["scoring_image"] != base["scoring_image"] or r["timing_protocol_id"] != base["timing_protocol_id"]
                    or [item["source_candidate_id"] for item in r["input_reports"]] != [parent, parent if control else c]
                    or (not control and r["device_packages"][c] != graph["package"]["sha256"])
                    or comparison_summary(r)["shapes"]["L04"] != run["summary"]["shapes"]["L04"]):
                raise ValueError("incompatible paired evidence")
            if "parent_package" not in table:
                matches = [p for p in CACHE.glob("*/"+parent+".json") if digest(p) == r["device_packages"][parent]]
                match, = matches
                if read(match)["cases"][key] != pkg["cases"][key]:
                    raise ValueError("parent L04 differs from G0")
                table["parent_package"] = receipt(match)
            if r["device_packages"][parent] != table["parent_package"]["sha256"]:
                raise ValueError("different parent packages")
        decision = assess_windows(trial["runs"], ["L04"])
        if decision != trial["decision"] or decision["shapes"]["L04"] != event["shapes"]["L04"]:
            raise ValueError("changed decision")
        result = decision["shapes"]["L04"]
        table[layout] = dict(status=result["status"], speedup=median(result["speedups"]),
                             speedups=result["speedups"], code=static["code_sha256"],
                             vgpr=static["vgpr_count"], lds=static["dynamic_lds_bytes"],
                             source=c, evidence=receipt(path/"paired/windows.json"))
    original = table.pop("parent_package")
    if len(history) != 3 or set(table) != set(LAYOUTS) or len({x["code"] for x in table.values()}) != 3:
        raise ValueError("require three distinct device programs")
    return dict(g0=start["candidate"], pci=start["pci"], parent=original,
                inputs=[receipt(folder/n) for n in ("plan.json", "result.json")],
                targets={"L04": target}, hardware=dict(vgpr=resources["vgpr_count"],
                lds=resources["dynamic_lds_bytes"]), table=table)


def payload(study, arm, previous):
    hardware = arm == "model_hardware"
    target = study["targets"]["L04"]
    facts = {"shape": target["shape"]}
    if arm != "model_blind":
        facts["wall_us"] = target["wall_us"]
    if hardware:
        facts.update(study["hardware"], kernel_us=target["kernel_us"])
    history = []
    if arm != "model_blind":
        for name in previous:
            result = study["table"][name]
            row = dict(choice=name, status=result["status"], speedup=round(result["speedup"], 5))
            if hardware:
                row.update(vgpr=result["vgpr"], lds=result["lds"])
            history.append(row)
    return dict(targets={"L04": facts}, history=history,
                available={k: v for k, v in LAYOUTS.items() if k not in previous})


def score(table, order):
    if len(order) > 2 or len(order) != len(set(order)) or not set(order) <= set(table):
        raise ValueError("illegal replay")
    wins = [k for k in order if table[k]["status"] == "gain"]
    winner = max(wins, key=lambda k: table[k]["speedup"]) if wins else None
    return dict(order=order, first_gain=order.index(wins[0])+1 if wins else None, winner=winner,
                code=table[winner]["code"] if winner else None,
                speedup=table[winner]["speedup"] if winner else 1.)


def protocol(folders):
    studies = [historical(p.resolve()) for p in folders]
    if len({s["g0"] for s in studies}) != len(studies):
        raise ValueError("repeated start")
    return dict(kind="retrospective L04 ordering, known outcomes", studies=studies,
                sources=[receipt(p) for p in (Path(__file__), ROOT/"agent/reduce_planner.py",
                                              ROOT/"optimization/shape_gates.py", CONFIG)],
                budget=2, fixed=["mirror", "half"], resource_rule=["fold", "half"],
                random=[list(p) for p in itertools.permutations(LAYOUTS, 2)],
                arms=["model_blind", "model_wall", "model_hardware"], formal_performance_eligible=False)


def replay(root, spec):
    config = read(CONFIG)
    results = []
    for study in spec["studies"]:
        table = study["table"]
        row = dict(g0=study["g0"], fixed=score(table, spec["fixed"]),
                   resource_rule=score(table, spec["resource_rule"]),
                   random=[score(table, o) for o in spec["random"]])
        for arm in spec["arms"]:
            previous, requests = [], []
            for index in range(spec["budget"]):
                work = root/study["g0"][:12]/arm/str(index+1)
                data = payload(study, arm, previous)
                menu = {k: k for k in data["available"]}
                start = time.monotonic()
                try:
                    name = choose(work, config, menu, data, SYSTEM, start+180)
                except Exception as error:
                    state = work/"request-state.json"
                    status = read(state)["status"] if state.exists() else "not_dispatched"
                    requests.append(dict(error=type(error).__name__, status=status,
                                         elapsed=time.monotonic()-start, tokens=None))
                    break
                previous.append(name)
                decision = read(work/"decision.json")
                requests.append(dict(decision=receipt(work/"decision.json"),
                                     tokens=decision["usage"].get("total_tokens"),
                                     elapsed=time.monotonic()-start))
            row[arm] = dict(**score(table, previous), requests=requests, complete=len(previous)==spec["budget"])
            print(study["g0"][:10], arm, previous, flush=True)
        results.append(row)
        save(root/(study["g0"][:12]+".json"), row)
    save(root/"result.json", dict(plan=receipt(root/"plan.json"), results=results,
                                  new_compiles=0, new_device_measurements=0, formal_performance_eligible=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    plan = protocol(args.folders)
    if not args.run:
        args.root.mkdir(parents=True)
        save(args.root/"plan.json", plan)
    elif read(args.root/"plan.json") == plan and {p.name for p in args.root.iterdir()} == {"plan.json"}:
        replay(args.root, plan)
    else:
        raise ValueError("require a fresh, frozen experiment")
