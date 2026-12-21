"""Paired BW1000 development pilot. Run from a frozen project checkout on Linux."""

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from agent.advisor import Advisor
from agent import diverse_generation as dual
from optimization import continuous_inheritance as ci
from optimization.study_runtime import model_slot
from runner.process import save

OUT = Path(os.environ["PAIR_OUT"]).resolve()
SEEDS = (41, 89, 137)
SCALAR = ["scalar_" + str(n) for n in (64, 128, 256, 512)]
MMAC = [
    "mmac_" + x
    for x in ("64_64_16", "64_64_32", "64_128_32", "128_64_32", "128_128_16", "128_128_32", "128_128_64")
]
LN = ["reload", "parallel", "cache", "both"]
FIRST = [x + "_128" for x in LN[1:]]
PLANS = [f"{x}_{n}" for x in LN for n in (64, 128, 256, 512)]
G0 = "reload_128"
FAMILIES = ("scalar_fma", "mmac_fragment")
SYSTEM = """你是 BW1000 (gfx936, wave64, 80 CU) 的 TileLang 算子工程师。根据指定形状和候选定义设计可执行方案。
优化完整调用 wall 时间。只输出 JSON，choice 决定生成的内核，reason 用一句中文说明假设和反证条件，限80字。
不要假设缺失的实测数据。所有输入输出 FP16，中间计算 FP32。无第三方库。"""
TASK = {
    "mm": "MatMul [M,N,K]=[1024,1024,1024], scalar_T=共享存储16x16x16标量乘加,T线程; "
    "mmac_M_N_K=矩阵指令,每块输出MxN,K分块,256线程。",
    "ln": "LayerNorm [512,4096],一块一行。reload=均值/中心方差/写出三次读X且写出内循环串行; "
    "parallel=仅并行写出; cache=仅保留首读X供复用; both=两者兼有。后缀是线程数。",
}
CONFIG = json.loads(Path("configs/source_optimization.json").read_bytes())
CONFIG["model"].pop("thinking_token_budget", None)
CONFIG["model"].update(enable_thinking=False, max_tokens=384, temperature=0.6, timeout_seconds=120)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ask(task, seed, arm, turn, choices, parent=None, history=None):
    tag = f"{task}-{seed}-{arm}-{turn}"
    folder = OUT / "requests" / tag
    folder.mkdir(parents=True, exist_ok=True)
    model = dict(CONFIG["model"], seed=seed * 10 + turn)
    payload = dict(task=TASK[task], stage=turn, parent=parent, menu=choices, history=history or [])
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": choices}, "reason": {"type": "string"}},
        "required": ["choice", "reason"],
        "additionalProperties": False,
    }
    advisor = Advisor(model, system=SYSTEM, response_schema=schema)
    if (folder / "decision.json").exists():
        if read(folder / "request.json") != advisor.request_data(payload):
            raise ValueError("request changed")
        receipt = read(folder / "request-state.json")
        saved = read(folder / "decision.json")
        if receipt["request_sha256"] != digest(folder / "request.json"):
            raise ValueError("request digest changed")
        if saved["choice"] is not None:
            raw = folder / "response.json"
            if receipt["status"] != "parsed" or receipt["response_sha256"] != digest(raw):
                raise ValueError("response digest changed")
            if (
                saved
                != advisor.parse_response(raw.read_bytes(), (folder / "request.json").stat().st_size)[0]
            ):
                raise ValueError("decision changed")
        return saved["choice"]
    try:
        with model_slot(
            folder,
            CONFIG,
            time.monotonic() + 300,
            "search",
            admission_policy="one_request_when_no_waiters",
            campaign=str(folder / "slot"),
        ):
            decision, _ = advisor.propose(payload, folder, 120)
        assert decision["choice"] in choices and decision["reason"].strip()
    except Exception as exc:
        if not (folder / "request.json").exists():
            raise
        decision = {"choice": None, "failure": repr(exc)[:240]}
    save(folder / "decision.json", decision)
    print(tag, decision, flush=True)
    return decision["choice"]


def opening():
    for j, seed in enumerate(SEEDS):
        ask("ln", seed, "shared", 1, FIRST, G0)
        arms = [("single", 1, SCALAR + MMAC), ("dual", 1, SCALAR), ("dual", 2, MMAC)]
        for arm, turn, menu in arms[::-1] if j % 2 else arms:
            ask("mm", seed, arm, turn, menu)


def run_job(label, pairs, full=False):
    folder = OUT / label
    folder.mkdir(exist_ok=True)
    job = dict(pairs=sorted({(a, b) for a, b in pairs if a and b and a != b}), full=full)
    if label == "reference":
        job["regression"] = True
    path = folder / "job.json"
    if path.exists():
        assert read(path) == json.loads(json.dumps(job))
    else:
        save(path, job)
    for w in range(3):
        sub = folder / f"w{w}"
        if (sub / "done.json").exists():
            assert read(sub / "device.dispatch.json")["returncode"] == 0
            assert read(sub / "runtime.json")["device"]["pci_bus_id"].lower() == os.environ["PAIR_PCI"]
            continue
        sub.mkdir()
        cmd = [
            sys.executable,
            "-m",
            "runner.device_pool",
            "--pci",
            os.environ["PAIR_PCI"],
            "--min-free-gib",
            "48",
            "--max-busy",
            "5",
            "--record",
            str(sub / "device.json"),
            "--",
            sys.executable,
            "-m",
            "scripts.paired_agent_worker",
            str(sub),
        ]
        subprocess.run(cmd, check=True, timeout=1200)


def initial():
    opening()
    pairs = [(G0, k) for k in FIRST] + [
        ("scalar_128", k) for k in ["mmac_64_64_32", "mmac_128_128_32", "mmac_128_128_64"]
    ]
    for folder in (OUT / "requests").glob("mm-*-*-*"):
        if int(folder.name.split("-")[-1]) <= (2 if "-dual-" in folder.name else 1):
            pairs.append(("scalar_128", read(folder / "decision.json")["choice"]))
    run_job("opening", pairs, True)


def stats(label, a, b):
    if not a or not b:
        return dict(outcome="no_decision")
    if a == b:
        return dict(outcome="same", median=1.0)
    root = OUT / label
    key = f"{a}--{b}"
    files = [root / "w0" / f"{key}.aa{i}.json" for i in range(2)]
    files += [root / f"w{i}" / f"{key}.json" for i in range(3)]
    if not all(p.exists() for p in files):
        return dict(outcome="unmeasured")
    iqrs, ratios, times = [], [], []
    for p in files:
        data = read(p)
        wall = []
        for k in ("reference", "candidate"):
            samples = data[k]["wall_group_mean_us"]["samples_us"]
            q1, mid, q3 = statistics.quantiles(samples, method="inclusive")
            assert len(samples) == 15 and mid > 0
            iqrs.append((q3 - q1) / mid)
            wall.append(mid)
        times.append(wall)
        ratios.append(wall[0] / wall[1])
    d = max(max(s, 1 / s) - 1 for s in ratios[:2])
    gate = 1 + max(0.03, 3 * d)
    ab = ratios[2:]
    if d > 0.1 or max(iqrs) > 0.1:
        outcome = "unstable"
    elif min(ab) >= gate:
        outcome = "confirmed"
    elif max(ab) <= 1 / gate:
        outcome = "loss"
    elif min(ab) > 1 / gate and max(ab) < gate:
        outcome = "flat"
    else:
        outcome = "unstable"
    return dict(
        outcome=outcome,
        aa=ratios[:2],
        ratios=ab,
        median=statistics.median(ab),
        gate=gate,
        max_iqr=max(iqrs),
        wall_us=times[2:],
    )


def step(label, state, choice, stage):
    a = ci.current_parent(state)
    x = stats(label, a, choice)
    ci.begin_round(state, parent_id=a, stage=stage, action="patch")
    ci.finish_round(
        state, parent_id=a, child_id=choice, outcome=x["outcome"], evidence=dict(job=label, **x)
    )


def trail(state, blind=False):
    out = []
    for row in state["lineage"]["rounds"]:
        item = dict(tried=row["child_id"])
        if not blind:
            x = row["evidence"]
            item.update(
                base=row["parent_id"],
                outcome=row["outcome"],
                wall_speedup=x.get("median"),
                wall_us=x.get("wall_us"),
            )
        out.append(item)
    return out


def init(name):
    return {
        "spec": {"inheritance": {"mode": ci.VERSION}},
        "best": name,
        "lineage": ci.initial_lineage(name, "algorithm_structure"),
    }


def decision(task, seed, arm, turn):
    return read(OUT / "requests" / f"{task}-{seed}-{arm}-{turn}" / "decision.json")["choice"]


def search():
    initial()
    ln, mm = {}, {}
    for seed in SEEDS:
        for arm in ("blind", "feedback", "inherit", "fixed"):
            name = f"ln-{seed}-{arm}"
            ln[name] = init(G0)
            child = "both_128" if arm == "fixed" else decision("ln", seed, "shared", 1)
            step("opening", ln[name], child, "algorithm_structure")
        for arm in ("single", "dual", "fixed"):
            name = f"mm-{seed}-{arm}"
            mm[name] = []
            if arm == "fixed":
                mm[name] = ["scalar_128", "mmac_64_64_32", "mmac_128_128_32", "mmac_128_128_64"]
            else:
                for t in range(1, 3 if arm == "dual" else 2):
                    mm[name].append(decision("mm", seed, arm, t))
    save(OUT / "initial-state.json", dict(ln=ln, mm=mm))
    for t in [2, 3, 4]:
        label = f"step{t}"
        pairs, proposals = [], {}
        for j, seed in enumerate(SEEDS):
            if t <= 3:
                arms = ["blind", "feedback", "inherit", "fixed"]
                for arm in arms[j:] + arms[:j]:
                    name = f"ln-{seed}-{arm}"
                    state = ln[name]
                    best = ci.current_parent(state)
                    parent = best if arm == "inherit" else G0
                    menu = [
                        k
                        for k in PLANS
                        if k != G0 and k not in [r["child_id"] for r in state["lineage"]["rounds"]]
                    ]
                    if arm == "inherit":
                        menu = [k for k in menu if k.split("_")[0] == parent.split("_")[0]]
                    choice = (
                        ["both_64", "both_256"][t - 2]
                        if arm == "fixed"
                        else ask("ln", seed, arm, t, menu, parent, trail(state, arm == "blind"))
                    )
                    proposals[name] = choice
                    pairs.append((best, choice))
            for arm in ("single", "dual") if j % 2 == 0 else ("dual", "single"):
                name = f"mm-{seed}-{arm}"
                past = mm[name]
                if arm == "dual" and t != 2:
                    continue
                for i in range(2 if arm == "dual" else 1):
                    first = past[i]
                    if not first:
                        past.append(None)
                        continue
                    family = SCALAR if first in SCALAR else MMAC
                    menu = [p for p in family if p not in past]
                    observed = []
                    for k, p in enumerate(past):
                        if not p or p not in family:
                            continue
                        stage = "opening" if k == 0 or arm == "dual" else f"step{k + 1}"
                        x = stats(stage, "scalar_128", p)
                        observed.append(
                            dict(
                                plan=p,
                                relative_to_scalar128=x.get("median"),
                                status=x["outcome"],
                                wall_us=x.get("wall_us"),
                            )
                        )
                    best = max(observed, key=lambda r: r["relative_to_scalar128"] or 0)["plan"]
                    child = ask("mm", seed, arm, 3 + i if arm == "dual" else t, menu, best, observed)
                    past.append(child)
                    pairs.append(("scalar_128", child))
        if t == 2:
            pairs.extend([("parallel_128", "both_128"), ("cache_128", "both_128")])
        run_job(label, pairs)
        for name, choice in proposals.items():
            step(label, ln[name], choice, "parallel_mapping")
        save(OUT / (label + "-state.json"), dict(ln=ln, mm=mm))
    return ln, mm


def tournament(plans, kind):
    events = []

    def pick(options):
        best = None
        for child in options:
            if not child:
                continue
            if not best:
                if all(
                    (OUT / "selection" / f"w{i}" / (child + ".json")).exists()
                    and read(OUT / "selection" / f"w{i}" / (child + ".json"))["passed"]
                    for i in range(3)
                ):
                    best = child
                continue
            result = stats("selection", best, child)
            events.append(dict(base=best, child=child, **result))
            if result["outcome"] == "confirmed":
                best = child
        return best

    if kind != "dual":
        return dict(best=pick(plans), events=events)
    group = dual.new_group("matmul_v1", ["D08"])
    for i, family in enumerate(FAMILIES):
        winner = pick(plans[i::2])
        if winner:
            result = stats("selection", "scalar_128", winner)
            if result["outcome"] not in ("same", "confirmed", "loss", "flat"):
                continue
            dual.add_candidate(
                group,
                family=family,
                candidate_id=winner,
                phase="g0" if winner == plans[i] else "structural_probe",
                status="confirmed",
                valid=True,
                stable_speedups={"D08": result["median"]},
                evidence=result,
                parent_id=plans[i] if winner != plans[i] else None,
            )
    selection = dual.select_group_winner(group)
    return dict(best=selection["winner_id"], events=events, group=group)


def confirm(ln, mm):
    pairs = []
    for plans in mm.values():
        for i, child in enumerate(plans):
            pairs += [(p, child) for p in ["scalar_128"] + plans[:i]]
    run_job("selection", pairs)
    selected = {name: tournament(seq, name.split("-")[-1]) for name, seq in mm.items()}
    save(OUT / "tournament.json", selected)
    comparisons = {}
    for seed in SEEDS:
        for task, arms, base in [
            ("ln", ["blind", "feedback", "inherit", "fixed"], G0),
            ("mm", ["single", "dual", "fixed"], "scalar_128"),
        ]:
            best = {}
            for arm in arms:
                key = f"{task}-{seed}-{arm}"
                best[arm] = ln[key]["best"] if task == "ln" else selected[key]["best"]
                if task == "ln":
                    first = ln[key]["lineage"]["rounds"][0]
                    best[arm + "First"] = first["child_id"] if first["promoted"] else G0
                else:
                    best[arm + "First"] = mm[key][1 if arm == "dual" else 0]
            for j, arm in enumerate(arms):
                for other in ["base", "torch", arm + "First"] + arms[:j]:
                    comparisons[f"{task}-{seed}-{arm}-vs-{other}"] = (
                        dict(best, base=base, torch="torch")[other],
                        best[arm],
                    )
    run_job("confirm", list(comparisons.values()))
    result = {name: dict(base=a, final=b, **stats("confirm", a, b)) for name, (a, b) in comparisons.items()}
    missing = [(v["base"], v["final"]) for v in result.values() if v["outcome"] == "unmeasured"]
    # The original run routed torch-vs-MMAC to LN. Keep its complete failure record.
    ref = [("torch", v["final"]) for k, v in result.items() if k.startswith("mm-") and k.endswith("-torch")]
    run_job("reference", ref)
    for k, v in result.items():
        if (v["base"], v["final"]) in missing and (v["base"], v["final"]) in ref:
            v.update(stats("reference", v["base"], v["final"]), supplement="reference")
    save(OUT / "reviewed.json", result)


def main():
    ln, mm = search()
    confirm(ln, mm)


def reopen():
    """Exploratory follow-up. Reopen structure on rejection while preserving accepted parents."""
    start = read(OUT / "initial-state.json")["ln"]
    arms = {s: start[f"ln-{s}-inherit"] for s in SEEDS}
    strict = read(OUT / "step4-state.json")["ln"]
    for t in (2, 3):
        pairs = []
        trial = {}
        for s, state in arms.items():
            if state["lineage"]["rounds"][0]["promoted"]:
                continue
            best = ci.current_parent(state)
            if best == G0:
                menu = [p for p in FIRST if p not in [x["tried"] for x in trail(state)]]
            else:
                menu = [p for p in PLANS if p.split("_")[0] == best.split("_")[0] and p != best]
            child = ask("ln", s, "reopen", t, menu, best, trail(state))
            trial[s] = child
            pairs.append((best, child))
        label = f"reopen{t}"
        run_job(label, pairs)
        for s, child in trial.items():
            step(
                label,
                arms[s],
                child,
                "algorithm_structure" if arms[s]["best"] == G0 else "parallel_mapping",
            )
    pairs = []
    for s, state in arms.items():
        if state["lineage"]["rounds"][0]["promoted"]:
            arms[s] = strict[f"ln-{s}-inherit"]
        for other in ("fixed", "inherit", "feedback"):
            pairs.append((strict[f"ln-{s}-{other}"]["best"], arms[s]["best"]))
    run_job("recheck", pairs + [("parallel_128", "both_128"), (G0, "parallel_128"), (G0, "cache_128")])
    save(OUT / "reopen.json", arms)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("pilot requires assertions enabled")
    main()
    reopen()
