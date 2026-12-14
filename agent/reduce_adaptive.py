"""Shape-local mechanism switching for the prepared ReduceSum transfer."""
import argparse
from itertools import product
from pathlib import Path
from statistics import median
import time

from agent.reduce_budget import resource_facts
from agent.reduce_planner import choose
from agent.reduce_rows import TARGETS, validate_transfer
from agent.reduce_search import check_baseline, compare, evaluate, read, validate_graph
from agent.source_scoring import bound, receipt, stage
from optimization.jobs import device_slot
from optimization.reduce_variants import ADAPTIVE, WIDE
from optimization.reduce_program import PROGRAMS
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.process import save

SYSTEM = """BW1000 Wave64。逐形状选择下次试验，目标是降低完整调用 wall_us。
kernel_us 是单独 Profile，不能与 wall 相减。speedup 大于 1 表示比当前版本快。
pack4 约束连续读取，unroll 展开列循环，wave64 每行用一个 wave 归约。
行分组已无收益。每行原为两 wave、每轮1024列、FP32 累加。长行对归约次序敏感。
只选 available 的组合编号，返回 choice、evidence（形状编号）、reason（一句可证伪预测）。"""
LIMIT = 3
PROGRAM_SYSTEM = """在 BW1000_H (80 CU, Wave64) 上逐形状选择下次 ReduceSum 试验。
目标是最小化完整调用 wall_us。kernel_us 单独采集。speedup>1 表示比父版快。
每行一块，FP16 读，FP32 累加，连续两组独立加载。v 是每线程每组元素数，t 是块线程数。
ordered 顺序累加两组，dual 用奇偶独立部分和，tree 先两两相加。wave 内 shuffle，跨 wave 通过 LDS 合并。
prefetch 保留父版 128 线程、1024 列分片及归约顺序，提前加载下一片。
L04 历史 pack4 超差，归约顺序敏感。l2_hit_pct 是父核 PMC 中位数。
probe_scalar_over_vector 是同卡读控制组的时间比，不能推断实际带宽饱和或直接作为收益。
根据历史验证或反驳 hypothesis。只返回 available 组合名 choice、形状 evidence 和一句可证伪预测 reason。"""


def program_menu(history, selected, diagnostics):
    """Expose three distinct arithmetic choices per shape, rotate mapping after feedback."""
    choices = {}
    for key in TARGETS:
        if key in selected:
            continue
        tried = [e for e in history if key in e["mapping"]]
        focus = diagnostics[key]["focus"]
        widths = (8,2) if focus == "try_vector_load" else (2,8)
        blocks = (64,128,256) if focus == "try_wave" else (128,64,256)
        used = {e["mapping"][key] for e in tried}
        rejected = {PROGRAMS[e["mapping"][key]][0] for e in tried
                    if e["feedback"][key]["status"] == "quality_failed"}
        choices[key] = []
        if rejected and "prefetch" not in used:
            choices[key].append("prefetch")
        for offset,order in enumerate(("ordered","dual","tree")):
            if order in rejected:
                continue
            # Prefer a new load width after a flat window, then change the wave count.
            visit = [(w,t) for t in blocks for w in widths]
            shift = (len(tried) + (0,2,1)[offset]) % len(visit)
            for w,t in visit[shift:] + visit[:shift]:
                name = f"{order}_v{w}_t{t}"
                if name not in used:
                    choices[key].append(name)
                    break
        if not choices[key]:
            del choices[key]
    if not choices:
        return {}
    return {"|".join(f"{k}={v}" for k,v in zip(choices,values)):dict(zip(choices, values))
            for values in product(*choices.values())}


def menu(history, selected):
    remaining = {k: [m for m in ADAPTIVE if not any(h["mapping"].get(k) == m for h in history)]
                 for k in TARGETS if k not in selected}
    keys = [k for k, choices in remaining.items() if choices]
    if not keys:
        return {}
    return {str(i): dict(zip(keys, values))
            for i, values in enumerate(product(*(remaining[k] for k in keys)), 1)}


def compact(facts, history, options):
    active = next(iter(options.values()))
    return {"targets": {k: {name: facts[k][name] for name in ("shape", "wall_us", "kernel_us")}
                        for k in active},
            "available": options,
            "history": [{k: {"tried": h["mapping"][k], **h["feedback"][k]}
                         for k in active if k in h["mapping"]} for h in history]}


def kernel_time(feedback, key, cid):
    if (feedback["source_candidate_id"] != cid or feedback["shape_id"] != key
            or tuple(feedback["shape"]) != WIDE[key]):
        raise ValueError("profile identity changed")
    return next(o["value"] for o in feedback["observations"] if o["name"] == "kernel_median_us")


def case_for(package, key):
    return package["cases"]["%dx%d" % WIDE[key]]


def profile(state, work, cid, key, slot):
    ref = state["candidates"][cid]["evaluation"]
    path, r = stage(state, work, "profile-" + key, "runner.profile",
                    ["--baseline-report", str(bound(ref)), "--shape-id", key,
                     "--implementation", "candidate"], [cid], slot)
    if r["baseline_sha256"] != ref["sha256"]:
        raise ValueError("profile report substituted")
    proof = r["analysis"]["feedback"]
    return kernel_time(read(bound(proof)), key, cid), proof


def failed_targets(work, mapping):
    main = read(work / "check.stage.json")["result"]
    check = read(bound({"path":main["report"], "sha256":main["report_sha256"]}))
    quality = read(work / "supplement/quality.json")
    data = read(bound({"path":quality["report"], "sha256":quality["sha256"]}))
    return rejected_shapes(check, data, mapping)


def rejected_shapes(check, data, mapping):
    cases = check["correctness"]["cases"]
    failures = {c["shape"] for c in data["checks"] if not c["passed"]}
    names = {"%dx%d" % WIDE[k]: k for k in mapping}
    for case in cases:
        if case["status"] == "provisional_pass":
            continue
        if (case["status"] != "numeric_fail" or case["shape_id"] not in mapping
                or (case["M"],case["N"]) != WIDE[case["shape_id"]]):
            raise ValueError("unattributed primary failure")
        failures.add("%dx%d" % (case["M"],case["N"]))
    expected = "numeric_fail" if any(c["status"] == "numeric_fail" for c in cases) else "provisional_pass"
    if (check["status"] != expected or len(cases) != 26
            or len(data["checks"]) != 170 or not failures or not failures <= names.keys()):
        raise ValueError("invalid or out-of-scope failure")
    return {names[k] for k in failures}


def attempt(state, work, prior, original, parent_package, hardware, event, seen, slot):
    parent = prior["candidate"]
    active = dict(event["mapping"])
    feedback = event["feedback"]
    for retry in range(2):
        if not active:
            return
        folder = work if not retry else work / "retry"
        def screen(cases, package):
            duplicates = [k for k in active if cases["%dx%d" % WIDE[k]] in seen[k]]
            if duplicates:
                save(folder / "duplicates.json", {"keys": duplicates, "package": receipt(package)})
                raise Duplicate(duplicates)
            validate_graph(parent_package["cases"], cases, {}, active)
        try:
            cid = evaluate(state, folder, original, prior["branches"], slot,
                           wide={**prior["wide"], **active}, before_score=screen)
        except Duplicate as exc:
            rejected, reason = exc.args[0], "duplicate"
        except RuntimeError:
            log = folder / "compile/process.log"
            if not log.exists() or not any(s in log.read_text(errors="replace") for s in
                     ("LayoutInferenceError", "tvm.error.InternalError", "Compilation error", "Semantic Check")):
                raise
            rejected, reason = list(active), "compile_failed"
        else:
            if cid is not None:
                break
            parity = folder / "parity/parity.json"
            if parity.is_file() and not read(parity)["passed"]:
                if set(active) != {"L04"}:
                    raise ValueError("unexpected parity scope")
                feedback["L04"] = {"status":"order_changed"}
                return
            rejected, reason = failed_targets(folder, active), "quality_failed"
        for k in rejected:
            feedback[k] = {"status":reason}
            del active[k]
    else:
        for k in active:
            feedback[k] = {"status":"retry_limit"}
        return
    pkg = read(bound(read(folder / "changes.json")["package"]))
    resources = resource_facts(pkg, hardware, active)
    checks = compare(state, work / "paired", parent, cid, active, slot)["shapes"]
    event.update(candidate=cid, compiled=resources, shapes=checks, profiles={})
    for k, result in checks.items():
        seen[k].append(case_for(pkg, k))
        status = result["status"]
        row = {"status": status}
        if status != "unstable":
            row["speedup"] = round(median(result["speedups"]), 4)
        regs = resources[k]
        if regs.get("vgpr_spill_count") or regs.get("sgpr_spill_count"):
            row["warning"] = "register spill"
        kernel, proof = profile(state, work, cid, k, slot)
        row["kernel_us"] = kernel
        event["profiles"][k] = proof
        feedback[k] = row


class Duplicate(Exception):
    pass


def prior_failure(folder, start, prior):
    changes = read(folder / "changes.json")
    model = read(folder / "proposal.json")["mapping"]
    check = read(folder / "check.stage.json")["result"]
    report = read(bound({"path":check["report"],"sha256":check["report_sha256"]}))
    quality = read(folder / "supplement/quality.json")
    source = read(folder.parent / "plan.json")
    if (read(bound(source["start"])) != start or source["parent"] != prior["candidate"]
            or changes["wide"] != {**prior["wide"],**model} or changes["choices"] != prior["branches"]
            or quality["candidate"] != report["source_candidate_id"] or changes["candidate"] != quality["candidate"]
            or quality["package"] != changes["package"]["sha256"] or quality["pci"] != start["pci"]
            or report["device_packages"][quality["candidate"]] != quality["package"]
            or report["inputs"] != read(bound(start["timed"]))["inputs"]
            or not set(model.values()) <= PROGRAMS.keys() or failed_targets(folder,model) != set(model)):
        raise ValueError("incompatible rejection history")
    bound(changes["package"])
    return {"mapping":model, "status":"rejected", "source":"history",
            "feedback":{k:{"status":"quality_failed"} for k in model},
            "evidence":[receipt(folder / name) for name in ("changes.json","check.stage.json","supplement/quality.json")]}


def run(root, out, *, probes=None, fixed=False, propose_only=False, first=None, failed=None,
        schedules=False, load_slots=False):
    schedules = schedules or load_slots
    start = read(root / "start/baseline.json")
    base, original = check_baseline(start)
    prior = read(root / "transfer/result.json")
    validate_transfer(prior)
    state, parent = prior["state"], prior["candidate"]
    changes = read(root / "transfer/package/changes.json")
    pkg = read(bound(changes["package"]))
    report = read(bound(state["candidates"][parent]["evaluation"]))
    hardware = read(ROOT / "hardware/hardware.json")["hip_properties"]
    if ((not propose_only and verify_assigned_device() != base["device"]) or hardware["pci_bus_id"] != start["pci"]
            or changes["candidate"] != parent or changes["choices"] != prior["branches"]
            or changes["wide"] != prior["wide"] or state["spec"]["baseline"] != start["timed"]
            or report["device_packages"][parent] != changes["package"]["sha256"]
            or any(report[k] != base[k] for k in ("device","inputs","task_hash","launch_binding"))):
        raise ValueError("incompatible transfer")
    validate_graph(original["cases"], pkg["cases"], prior["branches"], prior["wide"])
    profiles = read(root / "profile/index.json")
    facts = {}
    for key in TARGETS:
        if case_for(original, key) != case_for(pkg, key):
            raise ValueError("baseline kernel differs")
        feedback = read(bound(profiles[key]))
        metadata = read(bound(profiles[key]).with_name("metadata.json"))
        if (metadata["baseline_sha256"] != start["timed"]["sha256"]
                or metadata["analysis"]["feedback"] != profiles[key]):
            raise ValueError("profile not bound to baseline")
        row = next(r for r in report["timing"]["shapes"] if r["shape_id"] == key)
        facts[key] = {"shape": WIDE[key], "wall_us": round(row["candidate"]["wall_group_mean_us"]["median_us"], 4),
                      "kernel_us": kernel_time(feedback, key, start["candidate"])}
    config = read(ROOT / "configs/source_optimization.json")
    out.mkdir(parents=True)
    plan = {"start":receipt(root / "start/baseline.json"), "parent":parent, "limit":LIMIT,
            "facts":facts, "profiles":{k:profiles[k] for k in TARGETS}, "menu":ADAPTIVE,
            "holdout":[[7,129],[67,513],[130,1023],[517,4095],[2051,4096],[1021,8191]],
            "sources":[receipt(ROOT / path) for path in ("agent/reduce_adaptive.py",
                       "agent/reduce_search.py","optimization/reduce_variants.py","agent/reduce_planner.py")]}
    if probes:
        from analysis.reduce_diagnosis import diagnose
        if hardware["wavefront_size"] != 64 or not hardware["arch"].startswith("gfx936:"):
            raise ValueError("programs require gfx936 Wave64")
        diagnosis = diagnose(probes, start, base["scoring_image"], out)
        plan.update(diagnosis=diagnosis, menu=PROGRAMS, fixed=fixed)
        plan["sources"].extend(receipt(ROOT / path) for path in
                               ("analysis/reduce_diagnosis.py","optimization/reduce_program.py",
                                "optimization/reduce_probe.py","runner/native/reduce_probe.hip"))
    history, selected = [], {}
    if schedules:
        from agent.reduce_stream import configure, propose
        if not probes or failed or first:
            raise ValueError("stream trials require probes and a fresh history")
        configure(plan, start)
        plan["load_slots"] = load_slots
    if failed:
        if not probes:
            raise ValueError("prior failure requires program mode")
        history.append(prior_failure(failed, start, prior))
        plan["previous_failure"] = history[0]
    save(out / "plan.json", plan)
    seen = {k:[case_for(pkg, k)] for k in TARGETS}
    state["started"] = time.time()
    state["spec"]["limits"]["wall"] = 2700
    deadline = time.monotonic() + 2700
    for turn in range(1, plan["limit"]+1):
        if schedules:
            if selected:
                break
            options = None
        else:
            options = (program_menu(history, selected, diagnosis["shapes"]) if probes
                       else menu(history, selected))
            if not options:
                break
        work = out / str(turn)
        work.mkdir()
        model_dir = work / "model"
        if schedules:
            use_model = not fixed
            mapping = propose(work, config, plan, history, deadline)
        else:
            payload = compact(facts, history, options)
            if probes:
                for k, row in payload["targets"].items():
                    row.update(diagnosis["shapes"][k]["prompt"])
            use_model = len(options) > 1 and not fixed
            save(work / "options.json", payload)
            if first and turn == 1:
                if (not use_model or not (first / "decision.json").exists()
                        or read(first.parent.parent / "plan.json") != read(out / "plan.json")):
                    raise ValueError("cannot replay a proposal for another plan")
                model_dir = first
            mapping = (choose(model_dir, config, options, payload, PROGRAM_SYSTEM if probes else SYSTEM, deadline)
                       if use_model else next(iter(options.values())))
        event = {"mapping":mapping, "feedback":{}, "source":"model" if use_model else "controller"}
        if use_model:
            event["decision"] = receipt(model_dir / "decision.json")
        save(work / "proposal.json", event)
        if propose_only:
            print(mapping, flush=True)
            return
        if mapping:
            with device_slot(wait_seconds=60) as slot:
                attempt(state, work, prior, original, pkg, hardware, event, seen, slot)
        else:
            event["feedback"]["L04"] = {"status":"invalid_schedule"}
        event["status"] = "measured" if "candidate" in event else "rejected"
        history.append(event)
        for key, row in event.get("shapes", {}).items():
            if row["status"] == "gain":
                selected[key] = mapping[key]
        save(work / "checkpoint.json", {"history":history,"selected":selected})
        print(turn, mapping, event["feedback"], flush=True)
    save(out / "result.json", {"state":state, "history":history, "selected":selected})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--probes", type=Path, help="bound wide-row diagnostic folder")
    cli.add_argument("--fixed", action="store_true", help="use first legal proposal without model calls")
    cli.add_argument("--schedules", action="store_true", help="L04 order-preserving TileLang snippets")
    cli.add_argument("--load-slots", action="store_true", help="L04 snippets with one insertion point per load")
    cli.add_argument("--propose-only",action="store_true", help="plan from existing evidence without running kernels")
    cli.add_argument("--first",type=Path, help="reuse a checked first model decision directory")
    cli.add_argument("--failed",type=Path, help="verified previously rejected program trial")
    args = cli.parse_args()
    run(args.root.resolve(), args.out.resolve(), probes=args.probes and args.probes.resolve(), fixed=args.fixed,
        propose_only=args.propose_only, first=args.first and args.first.resolve(),
        failed=args.failed and args.failed.resolve(), schedules=args.schedules, load_slots=args.load_slots)
