"""Three schedule decisions per arm on identical, independently delivered v2 G0s."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from agent.backend import comparison_summary
from agent.generation import read
from agent.schedule_policy import propose, shortlist
from agent.source_scoring import bound, noise_gate, pair, receipt, stage
from agent.v2_suite import CONFIG, HARDWARE, SHAPES, admitted, final_rows, screen
from optimization.candidates import CandidateStore
from optimization.device_worker import CACHE
from optimization.jobs import device_slot
from optimization.shape_program import materialize
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.contract import ROOT
from runner.process import save


def inputs(directory, task):
    start = read(directory/"start/baseline.json")
    base = read(bound(start["timed"]))
    original = start["candidate"]
    generation = read(bound(start["generation"]))
    validation = read(bound(start["validation"]))
    delivery = read(bound(start["delivery"]))
    result = read(directory/"result.json")
    if (base["task_key"] != task or base["status"] != "provisional_pass"
            or result["g0"] != original or base["source_candidate_id"] != original
            or base["source_hash"] != start["source_sha256"]
            or not validation["passed"] or generation["origin"] != "model"
            or generation["candidate"] != delivery["candidate"]
            or validation["candidate"] != generation["candidate"] or validation["pci"] != start["pci"]
            or list(validation["source_hashes"].values()) != [start["source_sha256"]]
            or generation["independent_validation"] != start["validation"]
            or generation["delivery_receipt"] != start["delivery"]
            or not delivery["independent_generated_deliverable"]
            or base["device_packages"][original] != start["package"]["sha256"]
            or base["device"]["pci_bus_id"] != start["pci"]
            or receipt(SHAPES)["sha256"] != start["shape_spec"]["sha256"]):
        raise ValueError("invalid generated baseline")
    record = read(directory/"profile/initial.stage.json")["result"]
    meta = read(bound(dict(path=record["report"], sha256=record["report_sha256"])))
    profile = read(bound(meta["analysis"]["feedback"]))
    if (meta["baseline_sha256"] != start["timed"]["sha256"]
            or profile["source_candidate_id"] != original or profile["device"] != base["device"]
            or profile["source_hash"] != base["source_hash"] or profile["task_hash"] != base["task_hash"]):
        raise ValueError("profile belongs to another baseline")
    hw = read(HARDWARE)["hip_properties"]
    if (hw["pci_bus_id"] != start["pci"] or not hw["arch"].startswith("gfx936")
            or hw["wavefront_size"] != 64 or hw["max_threads_per_block"] < 1024):
        raise ValueError("requires the registered gfx936 target")
    shapes = {r["shape_id"]: r["values"] for r in task_shapes(task)}
    cases = read(bound(start["package"]))["cases"]
    timing = comparison_summary(dict(status="diagnostic_measured", full_shape_ids=list(shapes),
                                     timing=base["timing"]))["shapes"]
    facts = {}
    for key, dims in shapes.items():
        call, = cases[geometry(dims)]["graph"]["calls"]
        facts[key] = [dims, *[round(timing[key][side]["median_us"], 3)
                              for side in ("candidate", "reference")],
                      math.prod(call["grid"]), math.prod(call["block"])]
    observed = {o["name"]: o["value"] for o in profile["observations"]
                if o["name"] in ("kernel_median_us", "launch0.dynamic_shared_bytes",
                                 "occupancy", "memory_bandwidth")}
    payload = dict(shapes=facts, profile=dict(shape=profile["shape_id"], **observed),
                   hardware={k: hw[k] for k in ("arch", "wavefront_size", "compute_units",
                             "max_threads_per_block", "shared_memory_per_block_bytes", "registers_per_block")})
    return start, base, payload, cases


def geometry(dims):
    return "x".join(map(str, dims))


def fingerprints(cases, dims):
    return {k: hashlib.sha256(json.dumps(cases[geometry(v)], sort_keys=True).encode()).hexdigest()
            for k, v in dims.items()}


def freeze(source, out):
    starts = {}
    for row in load_shape_spec()["tasks"]:
        task = row["task_key"]
        folders = [source / name / task for name in ("recovery", "matrix-memory", "")]
        folder = next(p for p in folders if (p/"result.json").is_file())
        start, base, facts, _ = inputs(folder, task)
        starts[task] = dict(origin=receipt(folder/"start/baseline.json"), facts=facts,
                            profile=receipt(folder/"profile/initial.stage.json"))
    files = ["agent/schedule_policy.py", "optimization/shape_program.py", "optimization/matrix_mmac.py",
             "optimization/reduce_width.py", "agent/source_scoring.py", "optimization/shape_gates.py",
             "agent/v2_suite.py", "agent/schedule_search.py"]
    plan = dict(starts=starts, dependencies=[receipt(p) for p in [CONFIG, SHAPES, HARDWARE,
                *(ROOT/f for f in files)]], arms=["model", "fixed"], rounds=3, target=1.5,
                calibration=2, confirmations=3, formal_performance_eligible=False)
    out.mkdir()
    save(out/"plan.json", plan)


class Trial:
    def __init__(self, root, task):
        self.task = task
        self.plan = receipt(root/"plan.json")
        spec = read(bound(self.plan))
        for ref in spec["dependencies"]:
            bound(ref)
        entry = spec["starts"][task]
        bound(entry["profile"])
        directory = bound(entry["origin"]).parents[1]
        start, self.base, self.facts, cases = inputs(directory, task)
        if self.facts != entry["facts"]:
            raise ValueError("hardware or workload changed")
        self.dims = {k: row[0] for k, row in self.facts["shapes"].items()}
        self.graphs = fingerprints(cases, self.dims)
        self.store = CandidateStore()
        self.g0 = start["candidate"]
        self.parent = self.store.load(self.g0)
        self.pci = start["pci"]
        self.out = root/task
        (self.out/"admissions").mkdir(parents=True, exist_ok=True)
        self.state = dict(started=time.time(), spec=dict(baseline=start["timed"], cpu_affinity=[16],
                          limits=dict(wall=7200)), candidates={self.g0: dict(evaluation=start["timed"])})

    def build(self, routes):
        return materialize(self.store, self.parent, self.task,
                           {tuple(self.dims[k]): v for k, v in routes.items()}, self.base["shape_spec"]).id

    def measure(self, folder, label, cid):
        args = ["--task", self.task, "--scope", "all", "--candidate-id", cid]
        for key, value in self.base["plan"].items():
            args += ["--"+key, str(value)]
        with admitted(self.out, self.pci), device_slot(wait_seconds=60) as slot:
            path, data = stage(self.state, folder, label, "runner.evaluate", args, [cid], slot)
        if (data["source_candidate_id"] != cid or any(data[k] != self.base[k] for k in
                ("inputs", "device", "scoring_image", "scorer_memory", "task_hash", "timing_protocol_id",
                 "launch_binding", "plan", "shape_set_sha256", "tolerance_record"))):
            raise ValueError("evaluation binding changed")
        pkg, = [p for p in CACHE.glob("*/"+cid+".json")
                if receipt(p)["sha256"] == data["device_packages"][cid]]
        graphs = fingerprints(read(pkg)["cases"], self.dims)
        if data["status"] == "provisional_pass":
            if ([r["case_id"] for r in data["correctness"]["cases"]] !=
                    [r["case_id"] for r in self.base["correctness"]["cases"]]):
                raise ValueError("missing checks")
            self.state["candidates"][cid] = dict(evaluation=receipt(path))
        return receipt(path), data, graphs

    def paired(self, folder, label, cid):
        with admitted(self.out, self.pci), device_slot(wait_seconds=60) as slot:
            proof, summary = pair(self.state, folder, label, self.g0, cid, slot)
        data = read(bound(proof))
        if (data["device"] != self.base["device"] or data["inputs"] != self.base["inputs"]
                or [r["source_candidate_id"] for r in data["input_reports"]] != [self.g0, cid]):
            raise ValueError("pair binding changed")
        return dict(label=label, report=proof, summary=summary)

    def run(self, arm):
        folder = self.out/arm
        folder.mkdir(exist_ok=True)
        if (folder/"result.json").exists():
            raise ValueError("already completed")
        controls = [self.paired(self.out, label, self.g0) for label in ("control-1", "control-2")]
        gates = [noise_gate(r["summary"], dict(max_relative_iqr=.10, min_gain_floor=.03)) for r in controls]
        pool, history = {}, []
        for i in range(3):
            work = folder/f"turn-{i+1}"
            work.mkdir(exist_ok=True)
            routes = propose(work, self.task, self.facts, history, pool, arm == "fixed")
            cid = self.build(routes)
            print(arm, self.task, i+1, cid[:7], routes, flush=True)
            turn = dict(routes=routes, candidate=cid)
            if arm == "model":
                turn["model"] = receipt(work/"decision.json")
            report, data, graphs = self.measure(work, "candidate", cid)
            turn.update(evaluation=report, graphs=graphs)
            changed = {k for k in graphs if self.graphs[k] != graphs[k]}
            if not changed <= routes.keys():
                raise ValueError("unexpected graph outside schedule")
            if data["status"] != "provisional_pass":
                turn["failure"] = dict(status=data["status"], shapes=sorted({r["shape_id"] for r in
                      data["correctness"]["cases"] if r["status"] != "provisional_pass"}))
            elif not changed:
                turn["failure"] = "equivalent"
            else:
                run = self.paired(work, "explore", cid)
                turn["trial"] = run
                pool, turn["observed"] = shortlist(pool, routes, run["summary"]["shapes"], changed, gates)
            turn["pool"] = dict(pool)
            history.append(turn)
            save(work/"turn.json", turn)
            print("shortlist", {k: v["action"] for k, v in pool.items()}, turn.get("failure"), flush=True)
        selected = {k: v["action"] for k, v in pool.items()}
        final = self.build(selected)
        expected = {k: next(turn["graphs"][k] for turn in history if turn["routes"].get(k) == v)
                    for k, v in selected.items()}
        expected = {**self.graphs, **expected}
        checks, reports = [], []
        for i in range(3):
            ref, data, graphs = self.measure(folder, "final-"+str(i+1), final)
            if data["status"] != "provisional_pass" or graphs != expected:
                raise ValueError("merged dispatch failed correctness or graph verification")
            checks.append(ref)
            reports.append(data)
        if len({ref["sha256"] for ref in checks}) != 3:
            raise ValueError("duplicate evaluation")
        runs = controls + [self.paired(folder, label, final) for label in ("screen", "confirm-1", "confirm-2")]
        decision = screen(runs, list(self.dims))
        shapes = final_rows(reports, list(self.dims), decision["decision"])
        for k, row in shapes.items():
            row["action"] = selected.get(k)
            if k not in selected:
                row.update(status="retained_g0", meets_both=False)
        usable = (any(row["status"] == "gain" for row in shapes.values())
                  and all(row["status"] in ("retained_g0", "gain", "flat") for row in shapes.values())
                  and decision["usable"])
        save(folder/"result.json", dict(plan=self.plan, task=self.task, arm=arm, g0=self.g0, final=final,
             selected=selected, graphs=expected, controls=gates, history=history, evaluations=checks,
             runs=runs, decision=decision, shapes=shapes, deploy=final if usable else self.g0,
             formal_performance_eligible=False))
        print("complete", arm, self.task, decision["gains"], usable, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=("freeze", "model", "fixed"))
    parser.add_argument("source_or_task")
    args = parser.parse_args()
    root = args.directory.resolve()
    if args.action == "freeze":
        freeze(Path(args.source_or_task).resolve(), root)
    else:
        trial = Trial(root, args.source_or_task)
        with device_slot(trial.out/".schedule.lock"):
            trial.run(args.action)
