"""One development campaign per independently generated v2 operator."""
import argparse
from contextlib import contextmanager
import math
from pathlib import Path
import subprocess
import sys
import time

from agent import generation, source_campaign
from agent.backend import comparison_summary
from agent.generation import read
from agent.operator_skills import operator_prior
from agent.reduce_start import freeze_v2
from agent.source_scoring import bound, receipt, stage
from optimization.isolation import IMAGE
from optimization.jobs import device_slot
from optimization.qualification import run as qualify
from optimization.shape_gates import assess_windows
from optimization.shape_registry import load_shape_spec, task_shapes
from optimization.study_runtime import model_slot
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.device_pool import choose, scan
from runner.process import save

CONFIG = ROOT / "configs/source_optimization.json"
SHAPES = ROOT / "configs/thesis_dev_v2_shapes.json"
HARDWARE = ROOT / "hardware/hardware.json"
BUDGET = dict(model=3, patch=3, profile=2, pair=16, wall=5400)
REPAIR = {"model_invalid", "compile_fail", "numeric_fail", "failed", "preflight_failed", "counterexample_fail"}
FOCUS = """保持原接口及舍入，依据最慢形状的 Profile 与 v2 资源预测选择一个改动轴。
先区分小输入发射成本、长窄几何并行度、非整除尾部及吞吐瓶颈。只在满足前提的形状启用改动，其余走原分支。
保留完整调用，禁止导入现成实现。先给可执行补丁，before 逐字复制，shape_ids 与 affected_shapes 一致。
每轮检查设备图和正确性，解释什么观测会推翻假设。下一轮根据失败或实测变化调整，不重复等价图。
逐形状追求双基准 1.5 倍。局部稳定收益单独记录。"""


def plan(root):
    ids = read(root / "generation-ids.json")
    tasks = [t["task_key"] for t in load_shape_spec()["tasks"]]
    if set(ids) != set(tasks) or len(set(ids.values())) != len(tasks):
        raise ValueError("require one distinct generation per v2 task")
    starts = {}
    for task in tasks:
        path = generation.RUNS / ids[task]
        state = read(path / "generation.json")
        req = receipt(path / "prepared_request.json")
        if (state["origin"] != "model" or state["task"] != task or not state.get("requires_direct_source")
                or state["id"] != ids[task] or state["prepared_sha256"] != req["sha256"]):
            raise ValueError("generation identity changed")
        bound(state["config"])
        starts[task] = dict(run=ids[task], config=state["config"], request=req,
                            prior=operator_prior(task)["sha256"])
    return dict(starts=starts, shapes=receipt(SHAPES), hardware=receipt(HARDWARE),
                image=IMAGE, optimizer=receipt(CONFIG), budget=BUDGET, generation_budget=3,
                source=[receipt(p) for p in (Path(__file__), ROOT/"agent/reduce_start.py",
                        ROOT/"agent/source_campaign.py", ROOT/"optimization/hardware_guidance.py",
                        ROOT/"agent/operator_skills.py", ROOT/"optimization/shape_gates.py")],
                target=1.5, windows=[2, 3], cpu=[16], formal_performance_eligible=False)


@contextmanager
def admitted(out, pci):
    devices = read(ROOT/"env/device_mapping.json")["devices"]
    inventory = scan(devices)
    save(out / "admissions" / (str(time.time_ns()) + ".json"), dict(pci=pci, observations=inventory))
    choose([r if r["pci_bus_id"] == pci else {**r, "samples": []} for r in inventory],
           min_free_bytes=8*2**30, max_busy=10)
    if verify_assigned_device()["pci_bus_id"] != pci:
        raise ValueError("different PCI")
    yield


def service(config, name):
    return model_slot(ROOT/"results/source_optimization", read(config), time.monotonic()+900,
                      "v2-suite", admission_policy="one_request_when_no_waiters", campaign=name)


def finish_generation(out, run, pci):
    path = generation.RUNS / run / "generation.json"
    state = read(path)
    if state["status"] == "awaiting_device":
        with admitted(out, pci):
            try:
                state = generation.resume(run)
            except Exception:
                state = read(path)
                if state["status"] not in REPAIR:
                    raise
    while state["status"] in REPAIR and state["model_calls"] < 3:
        count = state["model_calls"]
        with admitted(out, pci), service(bound(state["config"]), run):
            try:
                state = generation.repair(run, budget=3)
            except Exception:
                state = read(path)
                if state["status"] not in REPAIR or state["model_calls"] == count:
                    raise
        if state["model_calls"] <= count:
            raise RuntimeError("no new repair")
    if state["status"] != "provisional_pass":
        raise ValueError("undelivered generation: "+state["status"])
    if state["task"] == "swiglu_fp16_v1":
        from agent.generation_verified import check_shapes
        with admitted(out, pci):
            if check_shapes(path.parent, state)["status"] != "verified":
                raise ValueError("SwiGLU engineering check failed")


def screen(rows, ids):
    """Development choice only. Never splice per-shape oracle times."""
    decision = assess_windows(rows, ids)
    status = [decision["shapes"][k]["status"] for k in ids]
    usable = "gain" in status and set(status) <= {"flat", "gain"}
    return dict(decision=decision, usable=usable, gains=status.count("gain"))


def final_rows(checks, ids, decision):
    if len(checks) != 3 or len(set(ids)) != 10:
        raise ValueError("incomplete windows or shapes")
    times = {k: [] for k in ids}
    iqrs = {k: [] for k in ids}
    for report in checks:
        shapes = report["timing"]["shapes"]
        if len(shapes) != len(ids) or set(times) != {r["shape_id"] for r in shapes}:
            raise ValueError("missing shape")
        stats = comparison_summary(dict(status="diagnostic_measured", full_shape_ids=ids,
                                        timing=report["timing"]))["shapes"]
        for r in shapes:
            speed = r["wall_speedup"]
            measured = stats[r["shape_id"]]
            if not math.isfinite(speed) or speed <= 0 or not math.isclose(speed, measured["speedup"]):
                raise ValueError("invalid wall ratio")
            times[r["shape_id"]].append(speed)
            iqrs[r["shape_id"]].append(max(measured[k]["relative_iqr"] for k in ("reference", "candidate")))
    results = {}
    for k, ratios in times.items():
        row = decision["shapes"][k] if decision else None
        results[k] = dict(pytorch=ratios, pytorch_relative_iqr=iqrs[k], g0=row["speedups"] if row else None,
                          status=row["status"] if row else "retained_g0",
                          meets_both=bool(row and row["status"] == "gain" and max(iqrs[k]) <= .1
                                          and min(ratios+row["speedups"]) >= 1.5))
    return results


def run(root, task):
    spec = read(root/"plan.json")
    if plan(root) != spec:
        raise ValueError("suite configuration changed")
    pci = read(HARDWARE)["hip_properties"]["pci_bus_id"]
    start = spec["starts"][task]
    out = root / task
    out.mkdir(exist_ok=True)
    (out / "admissions").mkdir(exist_ok=True)
    if (out/"result.json").exists():
        raise ValueError("already completed")
    name = "v2-"+task+"-"+start["run"][-6:]
    file = out/"start/baseline.json"
    if not file.exists():
        finish_generation(out, start["run"], pci)
        with admitted(out, pci):
            freeze_v2(start["run"], out/"start", task, prepared=True)
    baseline = read(file)
    base_path = bound(baseline["timed"])
    data = read(base_path)
    ids = [r["shape_id"] for r in task_shapes(task)]
    g0 = baseline["candidate"]
    if (read(bound(baseline["generation"]))["id"] != start["run"] or data["task_key"] != task
            or baseline["pci"] != pci or data["source_candidate_id"] != g0
            or [r["shape_id"] for r in data["timing"]["shapes"]] != ids):
        raise ValueError("baseline mismatch")
    seed = dict(spec=dict(baseline=baseline["timed"], cpu_affinity=[16], limits=dict(wall=1800)), started=time.time())
    origin = source_campaign.location(name)/"campaign.json"
    if not origin.exists():
        target = min(data["timing"]["shapes"], key=lambda r: r["wall_speedup"])["shape_id"]
        with admitted(out, pci), device_slot(wait_seconds=60) as slot:
            profile, _ = stage(seed, out/"profile", "initial", "runner.profile",
                               ["--baseline-report", str(base_path), "--shape-id", target,
                                "--implementation", "candidate"], [g0], slot)
        axis = ("tiling_resource" if task.startswith("matmul") else
                "memory_pipeline" if task_shapes(task)[0]["family"] in {"elementwise", "swiglu"}
                else "parallel_mapping")
        source_campaign.start(name, baseline=str(base_path), profile=str(profile.parent),
                              hardware_snapshot=HARDWARE, operator_skill=True, repair_feedback="v2",
                              repair_first=True, lifecycle_feedback=True, deterministic_stop=True,
                              mode="F3", stage=axis, focus=FOCUS, target_speedup=1.5, limits=BUDGET)
    if read(origin)["baseline"] != g0:
        raise ValueError("campaign mismatch")
    state = source_campaign.resume(name, device_turn=lambda: admitted(out, pci),
                                   model_turn=lambda: service(CONFIG, name))
    if state["pending"] is not None or state["status"] == "awaiting_review":
        raise RuntimeError("unfinished campaign")
    choices = {}
    selected, best, decision = g0, 0, None
    for cid, item in state["candidates"].items():
        if cid == g0 or not item["valid"] or item.get("equivalent_to"):
            continue
        with admitted(out, pci):
            path, result = qualify(name, cid, trial="all-shapes", complete_windows=True)
        row = screen(result["runs"], ids)
        choices[cid] = dict(**row, evidence=receipt(path), qualification=result["status"])
        if row["usable"] and row["gains"] > best:
            selected, best, decision = cid, row["gains"], row["decision"]
    seed["started"] = time.time()
    reports, refs = [], []
    for i in range(3):
        with admitted(out, pci), device_slot(wait_seconds=60) as slot:
            args = ["--task", task, "--scope", "all", "--candidate-id", selected]
            for key, value in data["plan"].items():
                args += ["--"+key, str(value)]
            path, report = stage(seed, out/"final", "window-"+str(i+1), "runner.evaluate", args, [selected], slot)
        if (report["status"] != "provisional_pass" or report["source_candidate_id"] != selected
                or any(report[k] != data[k] for k in ("task_hash", "device", "inputs", "plan",
                                                      "timing_protocol_id", "scoring_image", "launch_binding"))
                or len(report["correctness"]["cases"]) != len(data["correctness"]["cases"])):
            raise ValueError("invalid final evaluation")
        refs.append(receipt(path))
        reports.append(report)
    if len({r["sha256"] for r in refs}) != 3:
        raise ValueError("repeated final evaluation")
    save(out/"result.json", dict(plan=receipt(root/"plan.json"), campaign=receipt(origin),
         g0=g0, selected=selected, candidates=choices, used=state["used"], final=refs,
         shapes=final_rows(reports, ids, decision), formal_performance_eligible=False))


def queue(root):
    """Consume already dispatched generations serially. Never resend an unknown request."""
    spec = read(root/"plan.json")
    if spec != plan(root):
        raise ValueError("suite configuration changed")
    pci = read(HARDWARE)["hip_properties"]["pci_bus_id"]
    logs = root/"admissions"
    logs.mkdir(exist_ok=True)
    with device_slot(root/".queue.lock"):
        while True:
            pending = []
            progress = {}
            for task, start in spec["starts"].items():
                folder = root/task
                state = read(generation.RUNS/start["run"]/"generation.json")
                status = state["status"]
                if (folder/"result.json").exists():
                    result = read(folder/"result.json")
                    if result["plan"] != receipt(root/"plan.json"):
                        raise ValueError("result belongs to a different run")
                    progress[task] = dict(status="completed", result=receipt(folder/"result.json"))
                    continue
                if (folder/"interrupted.json").exists():
                    progress[task] = dict(status="interrupted", report=receipt(folder/"interrupted.json"))
                    continue
                progress[task] = dict(status=status, calls=state["model_calls"])
                if status in {"awaiting_device", "provisional_pass"} or (status in REPAIR and state["model_calls"] < 3):
                    pending.append(task)
            save(root/"progress.json", progress)
            if not pending:
                if not any(r["status"] in {"awaiting_model", "running"} for r in progress.values()):
                    return
                time.sleep(30)
                continue
            task = pending[0]
            record = logs/(str(time.time_ns())+".json")
            cmd = [sys.executable, "-m", "runner.device_pool", "--record", str(record), "--",
                   "bash", "-ec", 'test "$HLK_DEVICE_PCI" = "$1" || exit 78; shift; exec taskset -c 16 "$@"',
                   "_", pci, sys.executable, "-u", "-m", "agent.v2_suite", str(root), task]
            log = record.with_suffix(".log")
            with log.open("xb") as output:
                exitcode = subprocess.call(cmd, stdout=output, stderr=subprocess.STDOUT)
            if exitcode:
                message = log.read_text(errors="replace")
                if exitcode == 78 or any(x in message for x in ("no card meets", "slot is busy")):
                    time.sleep(60)
                    continue
                (root/task).mkdir(exist_ok=True)
                save(root/task/"interrupted.json", dict(code=exitcode, log=receipt(log)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("action")
    args = cli.parse_args()
    folder = args.root.resolve()
    if args.action == "freeze":
        if (folder/"plan.json").exists():
            raise ValueError("already frozen")
        save(folder/"plan.json", plan(folder))
    elif args.action == "queue":
        queue(folder)
    else:
        run(folder, args.action)
