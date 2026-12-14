"""Finite, equal proposal budgets for width-specific ReduceSum exploration."""
import argparse
import time
from pathlib import Path

from analysis.reduce_resources import compiled_resources
from agent.reduce_planner import choose
from agent.reduce_search import check_baseline, compare, evaluate, profile_index, read, shape_facts
from agent.source_scoring import bound, receipt
from optimization.isolation import IMAGE
from optimization.jobs import device_slot
from optimization.reduce_variants import MENU, WIDE, dispatch
from optimization.shape_gates import update
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save

SYSTEM = """选择一个未试的 ReduceSum 宽行优化。三个目标共享提案，独立筛选。
G0 与继承版本在目标上均为一行一块128线程、每轮1024列 FP32 部分和，跨 tile 串行后块归约。
读取FP16、累加FP32。禁止把累计间隔当成单次开销。已知L04对归约次序敏感，错误分支最多自动回退一次。
pack2 试连续两元素向量读，dual 试奇偶两组 tile 独立累加。每案只变一个轴。
使用目标自身 Profile 和完整调用时延。估计不能当作实测带宽或占用率。
compiled 是已编译设备包中的静态资源，按同形状比较寄存器数、溢出和每块 wave。
网格平均 wave 数不代表驻留数。线程和 LDS 只提供上界。不要把某个资源减少直接当成加速。
dual_target_us 是两个基准都达 1.5 倍的完整调用目标，required_logical_GBps 是对应的最低逻辑吞吐。
启动路径固定。若核时间已低于目标而 wall 超标，先说明固定调用开销风险。不同计时不可直接相减。
返回 choice、evidence (一个目标编号)、reason (预测与可证伪的条件)。"""
LIMIT = 3
SOURCES = ("agent/reduce_budget.py", "agent/reduce_search.py", "agent/reduce_planner.py",
           "optimization/reduce_variants.py", "optimization/shape_gates.py",
           "agent/reduce_holdout.py", "runner/reduce_quality.py", "analysis/reduce_resources.py")


def validate_plan(plan):
    if (plan["version"] != 3 or plan["order"] != list(MENU) or plan["budget"] != LIMIT
            or plan["repair_per_proposal"] != 1
            or plan["menu"] != {k: list(v) for k, v in MENU.items()}
            or plan["sources"] != [receipt(ROOT / path) for path in SOURCES]):
        raise ValueError("proposal space, budget or validation source changed")


def recoverable_shapes(check, supplement):
    """Discard only failing wide branches. A rebuilt bundle must repeat all gates."""
    if check["status"] != "provisional_pass" or len(check["correctness"]["cases"]) != 26:
        return []
    keys = {f"{m}x{n}": k for k, (m, n) in WIDE.items()}
    failed = {r["shape"] for r in supplement["checks"] if not r["passed"]}
    if not failed or not failed <= keys.keys() or len(supplement["checks"]) != 170:
        return []
    return sorted(set(WIDE) - {keys[k] for k in failed})


def inherited_choices(changes, winner):
    choices = changes["choices"]
    dispatch(choices)
    if (changes["candidate"] != winner["candidate"] or changes.get("wide")
            or set(choices) != {k for k, v in winner["decisions"]["shapes"].items()
                               if v["status"] == "gain"}):
        raise ValueError("unconfirmed inherited branches")
    return choices


def resource_facts(package, hardware, targets):
    return {k: compiled_resources(package["cases"][f"{WIDE[k][0]}x{WIDE[k][1]}"], hardware)
            for k in targets}


def require_baseline_gain(screen, cumulative):
    """A G0 check may veto a gain. Keep independent flat, loss and unstable results."""
    for key, row in screen["shapes"].items():
        if row["status"] == "gain" and cumulative["shapes"][key]["status"] != "gain":
            row["status"] = "unconfirmed"


def context(plan):
    start = read(bound(plan["start"]))
    base, original = check_baseline(start)
    old = read(bound(plan["previous"]))
    inherited = read(bound(plan["package"]))
    prior = old["candidate"]
    evaluation = old["pytorch"]["dispatch"]["reports"][0]
    report = read(bound(evaluation))
    if (not old["development_gain"] or old["g0"] != start["candidate"]
            or report["source_candidate_id"] != prior or report["inputs"] != base["inputs"]
            or report["device_packages"][prior] != plan["package"]["sha256"]
            or report.get("launch_binding") != base.get("launch_binding")
            or report["device"] != base["device"] or plan["image"] != IMAGE
            or verify_assigned_device()["pci_bus_id"] != start["pci"]):
        raise ValueError("previous winner is not compatible")
    from agent.reduce_search import validate_graph
    changes = read(bound(plan["changes"]))
    if changes["package"] != plan["package"]:
        raise ValueError("different inherited package")
    choices = inherited_choices(changes, old)
    validate_graph(original["cases"], inherited["cases"], choices)
    facts = {}
    for r in base["timing"]["shapes"]:
        k = r["shape_id"]
        if k in WIDE:
            profile = read(bound(plan["profiles"][k]))
            if (tuple(r["shape"]) != WIDE[k] or profile["shape_id"] != k
                    or profile["source_candidate_id"] != start["candidate"]):
                raise ValueError("unbound shape")
            facts[k] = shape_facts(base, r, profile, plan["profiles"][k])
    return start, original, inherited, prior, evaluation, facts, choices


def freeze(out, *, start=ROOT / "results/start/baseline.json", previous=ROOT / "results/combined"):
    base, _ = check_baseline(read(start))
    out.mkdir(parents=True)
    plan = {"version": 3, "image": IMAGE, "start": receipt(start), "profiles": profile_index(base),
            "previous": receipt(previous / "result.json"),
            "changes": receipt(previous / "dispatch/changes.json"),
            "package": read(previous / "dispatch/changes.json")["package"],
            "hardware": receipt(ROOT / "hardware/hardware.json"),
            "config": receipt(ROOT / "configs/source_optimization.json"),
            "menu": MENU, "order": list(MENU), "budget": LIMIT, "repair_per_proposal": 1,
            "holdout": [[31,257],[65,511],[513,4095],[2047,4097],[4097,1024],[1025,8191]],
            "sources": [receipt(ROOT / p) for p in SOURCES]}
    context(plan)
    save(out / "plan.json", plan)


def run(out, method):
    plan_file = out / "plan.json"
    plan = read(plan_file)
    validate_plan(plan)
    start, original, inherited, prior, evaluation, facts, choices = context(plan)
    hardware = read(bound(plan["hardware"]))["hip_properties"]
    if hardware["pci_bus_id"] != start["pci"]:
        raise ValueError("resource evidence belongs to a different PCI device")
    resources = resource_facts(inherited, hardware, WIDE)
    for key, data in resources.items():
        facts[key]["compiled"] = data
    config = read(bound(plan["config"]))
    g0 = start["candidate"]
    folder = out / method
    folder.mkdir()
    save(folder / "targets.json", facts)
    state = {"started": time.time(), "spec": {"baseline": start["timed"], "cpu_affinity":[16],
             "limits":{"wall":5400}}, "candidates":{g0:{"evaluation":start["timed"]},prior:{"evaluation":evaluation}}}
    history = []
    pool = {"g0": prior, "best": dict.fromkeys(WIDE, prior)}
    deadline = time.monotonic() + 5400
    remaining = list(plan["order"])
    for i in range(LIMIT):
        work = folder / str(i+1)
        choice = remaining[0]
        if method == "agent":
            payload = {"targets":facts, "current":pool["best"], "remaining_attempts":LIMIT-i,
                       "hardware":{k:hardware[k] for k in ("wavefront_size","compute_units","arch")},
                       "available":{k:dict(zip(("axis","tile","threads"),MENU[k])) for k in sorted(remaining)},
                       "observed":history}
            choice = choose(work / "model", config, {k:k for k in sorted(remaining)}, payload, SYSTEM, deadline)
        remaining.remove(choice)
        event = {"choice":choice, "axis":MENU[choice][0]}
        history.append(event)
        work.mkdir(exist_ok=True)
        save(work / "proposal.json", event)
        with device_slot(wait_seconds=60) as slot:
            try:
                cid = evaluate(state, work, original, choices, slot,
                               wide=dict.fromkeys(WIDE, choice), inherited=inherited)
                targets = sorted(WIDE)
                if cid is None:
                    stage = read(work / "check.stage.json")["result"]
                    check = read(bound({"path":stage["report"], "sha256":stage["report_sha256"]}))
                    targets = recoverable_shapes(check, read(work / "supplement/output/result.json"))
                    if targets:
                        event["rollback"] = sorted(WIDE.keys() - set(targets))
                        cid = evaluate(state, work/"retry", original, choices, slot,
                                       wide=dict.fromkeys(targets, choice), inherited=inherited)
            except RuntimeError:
                log = (work / "retry" if "rollback" in event else work) / "compile/process.log"
                if not log.exists() or not any(token in log.read_text(errors="replace")
                        for token in ("Tilelang Semantic Check", "LayoutInferenceError",
                                      "Compilation error", "tvm.error.InternalError")):
                    raise
                event["status"] = "compile_failed"
            except ValueError as exc:
                if str(exc) != "unexpected changed device graphs":
                    raise
                event["status"] = "device_scope_mismatch"
            else:
                if cid is None:
                    event["status"] = "quality_failed"
                else:
                    active = work / "retry" if "rollback" in event else work
                    changes = read(active / "changes.json")
                    if changes["candidate"] != cid:
                        raise ValueError("compiled evidence belongs to a different candidate")
                    event["compiled"] = resource_facts(read(bound(changes["package"])), hardware, targets)
                    screen = compare(state, work / "inherited", prior, cid, targets, slot)
                    event.update(status="measured", candidate=cid, shapes=screen["shapes"])
                    challengers = {pool["best"][s] for s in targets if screen["shapes"][s]["status"] == "gain"}
                    if challengers:
                        cumulative = compare(state, work / "g0", g0, cid, targets, slot)
                        rivals = {c:compare(state,work/c,c,cid,targets,slot) for c in sorted(challengers-{prior})}
                        require_baseline_gain(screen, cumulative)
                        pool = update(pool,cid,screen,rivals)
        save(work / "checkpoint.json", {"history":history, "pool":pool})
        print(method, choice, event["status"], pool["best"], flush=True)
    save(folder / "result.json", {"plan":receipt(plan_file), "pool":pool, "state":state, "history":history})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("action", choices=("freeze","fixed","agent"))
    cli.add_argument("--start", type=Path)
    cli.add_argument("--previous", type=Path)
    args = cli.parse_args()
    if args.start or args.previous:
        if not (args.start and args.previous and args.action == "freeze"):
            cli.error("--start and --previous must be supplied together for freeze")
        freeze(args.out.resolve(), start=args.start.resolve(), previous=args.previous.resolve())
    elif args.action == "freeze":
        freeze(args.out.resolve())
    else:
        run(args.out.resolve(), args.action)
