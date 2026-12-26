"""Two feedback rounds on wide reductions after transferring validated branches."""
import argparse
import time
from pathlib import Path

from agent.reduce_budget import resource_facts
from agent.reduce_planner import choose
from agent.reduce_search import (check_baseline, compare, evaluate, profile_index, read,
                                 shape_facts, validate_graph)
from agent.source_scoring import bound, receipt
from optimization.jobs import device_slot
from optimization.reduce_variants import ROW_GROUPS, WIDE
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save

TARGETS = ("L02", "L04")
SYSTEM = """在 BW1000 上为 L02 和 L04 选择下一组行映射。每行128线程、每轮1024列，
FP16 输入 FP32 累加。rows2/rows4 分别把 2/4 行映射到一个 256/512 线程块。
不改变每行分块，仍要验证数值。考虑 grid 减少、每块 wave、编译寄存器和 LDS。
静态上限不能视作实测驻留率。以逐形状完整调用为准。返回 choice、evidence 和可证伪的 reason。"""


def proposals(history):
    options = {}
    for left in ROW_GROUPS:
        for right in ROW_GROUPS:
            pair = dict(zip(TARGETS, (left, right)))
            if any(item["mapping"] == pair for item in history):
                continue
            if any(pair[k] == h["mapping"][k] for h in history for k in h.get("failed", [])):
                continue
            options[left + "_" + right] = pair
    return options


def transfer(root, previous, arm):
    """Transfer only the locked branch specifications. Rebuild on the new model source."""
    start = read(root / "start/baseline.json")
    base, original = check_baseline(start)
    locked = read(previous / "result.json")
    changes = read(previous / arm / "changes.json")
    if (not locked["passed"] or changes["candidate"] != locked["selected"][arm]
            or changes["wide"] != {"L01": "pack2"} or changes["choices"] != {"M03":[2,128], "L03":[2,128]}
            or base["device"] != verify_assigned_device()):
        raise ValueError("incompatible previous winner")
    g0 = start["candidate"]
    work = root / "transfer"
    work.mkdir()
    state = {"started": time.time(), "spec": {"baseline": start["timed"], "limits":{"wall":1800},
             "cpu_affinity":[16]}, "candidates":{g0:{"evaluation":start["timed"]}}}
    with device_slot(wait_seconds=60) as slot:
        cid = evaluate(state, work / "package", original, changes["choices"], slot, wide=changes["wide"])
        if not cid:
            raise ValueError("transfer quality failed")
        targets = [r["shape_id"] for r in base["timing"]["shapes"]]
        decision = compare(state, work / "g0", g0, cid, targets, slot)
    save(work / "result.json", dict(state=state, candidate=cid, previous=changes["candidate"],
         decisions=decision, branches=changes["choices"], wide=changes["wide"]))


def recheck_transfer(root):
    """One new A/A and A/B window after fresh admission, retaining the original."""
    start = read(root/"start/baseline.json")
    base, _ = check_baseline(start)
    work = root/"transfer"
    prior = read(work/"result.json")
    state = prior["state"]
    if (base["device"] != verify_assigned_device() or state["spec"]["baseline"] != start["timed"]
            or not any(v["status"]=="unstable" for v in prior["decisions"]["shapes"].values())):
        raise ValueError("no matching unstable transfer")
    folder = work/"recheck"
    folder.mkdir()
    state["started"] = time.time()
    with device_slot(wait_seconds=60) as slot:
        prior["decisions"] = compare(state,folder,start["candidate"],prior["candidate"],
                                     [r["shape_id"] for r in base["timing"]["shapes"]],slot)
    save(folder/"result.json",dict(prior,initial=receipt(work/"result.json")))
    validate_transfer(prior)


def accepted_transfer(root):
    path = root/"transfer/result.json"
    prior = read(path)
    retry = path.parent/"recheck/result.json"
    if retry.exists():
        revised = read(retry)
        if (revised["initial"] != receipt(path) or any(prior[k]!=revised[k] for k in
                ("candidate","previous","branches","wide"))):
            raise ValueError("changed transfer binding")
        prior = revised
    validate_transfer(prior)
    return prior


def validate_transfer(prior):
    expected = set(prior["branches"]) | set(prior["wide"])
    rows = prior["decisions"]["shapes"]
    if (len(rows) != 10 or not expected <= rows.keys()
            or any(r["status"] != ("gain" if k in expected else "flat") for k,r in rows.items())):
        raise ValueError("transfer not independently confirmed")


def run(root):
    start = read(root / "start/baseline.json")
    base, original = check_baseline(start)
    prior = read(root / "transfer/result.json")
    validate_transfer(prior)
    state, parent = prior["state"], prior["candidate"]
    changes = read(root / "transfer/package/changes.json")
    package = read(bound(changes["package"]))
    if (base["device"] != verify_assigned_device() or state["spec"]["baseline"] != start["timed"]
            or changes["candidate"] != parent or prior["wide"] != {"L01": "pack2"}
            or prior["branches"] != changes["choices"] or changes["wide"] != prior["wide"]):
        raise ValueError("unverified transfer")
    validate_graph(original["cases"], package["cases"], prior["branches"], prior["wide"])
    profiles = profile_index(base)
    hardware = read(ROOT / "hardware/hardware.json")["hip_properties"]
    if hardware["pci_bus_id"] != start["pci"]:
        raise ValueError("wrong hardware")
    config = read(ROOT / "configs/source_optimization.json")
    compiled = resource_facts(package, hardware, TARGETS)
    facts = {}
    for row in base["timing"]["shapes"]:
        key = row["shape_id"]
        if key in TARGETS:
            ref = profiles[key]
            facts[key] = shape_facts(base, row, read(bound(ref)), ref)
            facts[key]["compiled"] = compiled[key]
    if set(facts) != set(TARGETS):
        raise ValueError("missing targets")
    out = root / "rows"
    out.mkdir()
    save(out / "plan.json", {"start": receipt(root / "start/baseline.json"), "targets": facts,
                             "parent": parent, "menu": proposals([]), "limit": 2,
                             "holdout": [[13,127],[33,255],[129,1025],[515,4093],[2049,4096],[1023,8193]]})
    history, best = [], {}
    deadline = time.monotonic() + 2400
    state["started"] = time.time()
    state["spec"]["limits"]["wall"] = 2400
    for i in range(2):
        menu = proposals(history)
        if not menu:
            break
        work = out / str(i+1)
        payload = {"targets": facts, "available": menu, "history": history,
                   "hardware": {k: hardware[k] for k in ("compute_units", "wavefront_size", "arch")}}
        mapping = choose(work / "model", config, menu, payload, SYSTEM, deadline)
        event = {"mapping": mapping}
        history.append(event)
        save(work / "proposal.json", event)
        with device_slot(wait_seconds=60) as slot:
            cid = evaluate(state, work, original, prior["branches"], slot,
                           wide={**prior["wide"], **mapping})
            if cid is None:
                checks = read(work / "supplement/output/result.json")["checks"]
                failed = {r["shape"] for r in checks if not r["passed"]}
                event.update(status="rejected", failed=[k for k in TARGETS
                             if "%dx%d" % WIDE[k] in failed])
            else:
                package_ref = read(work / "changes.json")["package"]
                candidate = read(bound(package_ref))
                validate_graph(package["cases"], candidate["cases"], {}, mapping)
                screen = compare(state, work / "paired", parent, cid, TARGETS, slot)
                event.update(status="measured", candidate=cid, shapes=screen["shapes"],
                             compiled=resource_facts(candidate, hardware, TARGETS))
                for key, row in screen["shapes"].items():
                    if row["status"] == "gain" and key not in best:
                        best[key] = mapping[key]
        save(work / "checkpoint.json", {"history": history, "selected": best})
        print(mapping, event["status"], best, flush=True)
    save(out / "result.json", {"history": history, "selected": best, "state": state})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--transfer-from", type=Path)
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--arm", default="agent", choices=("agent","fixed"))
    options = parser.parse_args()
    if options.recheck:
        recheck_transfer(options.root.resolve())
    elif options.transfer_from:
        transfer(options.root.resolve(), options.transfer_from.resolve(), options.arm)
    else:
        run(options.root.resolve())
