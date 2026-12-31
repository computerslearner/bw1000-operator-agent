"""Replay a reviewed BW1000 source-bundle comparison on a registered shape."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

from agent.backend import comparison_summary
from optimization.hip_live_runner import validate_compute_card_selection
from runner.contract import ROOT, report_run_id
from runner.device_pool import MASKS, binding_environment, choose, scan
from runner.observation import digest, observation_task
from runner.process import save

VERSION = "1.0.0"


def read(path):
    return json.loads(path.read_bytes())


def verified(ref):
    path = (ROOT / ref["path"]).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Profile evidence must belong to the current project")
    if digest(path) != ref["sha256"]:
        raise ValueError(f"Input evidence changed: {path}")
    return path


def select_registered_device(rows, pci):
    """A replay must use its recorded compute PCI, never a substitute."""
    if len(rows) != 8 or any(len(row["samples"]) != 5 for row in rows):
        raise ValueError("Expected five observations for each of eight devices")
    eligible = [row if row["pci_bus_id"] == pci else {**row, "samples": []} for row in rows]
    selected = choose(eligible, min_free_bytes=40 * 2**30, max_busy=10)
    validate_compute_card_selection(selected["runtime_index"], selected["pci_bus_id"])
    return selected


def run_stage(out, tag, module, args, config, inventory):
    from optimization.jobs import device_slot

    stage = out / tag
    stage.mkdir()
    pci = config["pci"]
    lock = ROOT / "results/source_optimization" / (".card-" + pci.replace(":", "_") + ".lock")
    with device_slot(lock, wait_seconds=30):
        rows = scan(inventory, samples=5, interval=0.3)
        save(stage / "window.json", rows)
        selected = select_registered_device(rows, pci)
        run = report_run_id()
        command = [sys.executable, "-m", module, *args, "--run-id", run]
        save(stage / "command.json", {"command": command, "pci": pci, "runtime_index": selected["runtime_index"]})
        with (stage / "command.log").open("w") as log:
            subprocess.run(command, env=binding_environment(selected), stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=420, cwd=ROOT)
            if module == "runner.profile":
                directory = ROOT / "reports/profiles" / run
                subprocess.run([sys.executable, "-m", module, "--analyze", str(directory)],
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60, cwd=ROOT)
                report = directory / "analysis.json"
                files = ("analysis.json", "metadata.json", "trace.json", "trace.kernel.csv", "trace.hiptrace.csv")
            else:
                directory = ROOT / "reports/comparisons" / run
                report = directory / "report.json"
                files = ("report.json", "raw_timing.csv")
    for name in files:
        shutil.copyfile(directory / name, stage / name)
    save(stage / "source.json", {"path": str(report), "sha256": digest(report)})
    return read(report)


def classify(speed, margin, spread, upper):
    if not all(math.isfinite(v) for v in (speed, margin, spread, upper)):
        raise ValueError("Non-finite timing or threshold")
    if speed <= 0 or margin <= 0 or spread < 0 or upper < 0:
        raise ValueError("Invalid timing or threshold")
    if spread > upper:
        return "unstable"
    if speed >= 1 + margin:
        return "gain"
    if speed <= 1 / (1 + margin):
        return "regression"
    return "tie"


def run(config, out):
    from agent.source_scoring import noise_gate

    if config["version"] != VERSION:
        raise ValueError("Skill and config versions differ")
    paths = {k: verified(v) for k, v in config["evidence"].items()}
    limits, review = read(paths["limits"]), read(paths["review"])
    base, candidate = read(paths["parent"]), read(paths["candidate"])
    shape = config["shape_id"]
    if not (limits["fma"]["confirmed"] and limits["copy"]["confirmed"] and limits["pci"] == config["pci"]):
        raise ValueError("Missing confirmed ceilings for selected card")
    for tag, doc, registered in (("parent", base, "parent"), ("candidate", candidate, "child")):
        task, _ = observation_task(doc, full=True)
        if (doc["source_candidate_id"] != review[registered] or doc["device"]["pci_bus_id"] != config["pci"]
                or task.key != config["task_key"] or doc["inputs"]["cases"] != base["inputs"]["cases"]):
            raise ValueError("Contract, saved inputs, source or device mismatch")
        if not any(c["shape_id"] == shape for c in doc["coverage"]):
            raise ValueError("Shape missing from verified full evaluation")
        shutil.copyfile(paths[tag], out / (tag + "-evaluation.json"))
    if review["patch_sha256"] != digest(paths["patch"]):
        raise ValueError("Reviewed patch differs")
    for name in ("limits", "review", "patch", "hypothesis"):
        shutil.copyfile(paths[name], out / paths[name].name)
    policy = config["policy"]
    env = {k: v for k, v in os.environ.items() if k not in MASKS}
    live = json.loads(subprocess.check_output([sys.executable, "-m", "runner.device_pool", "--enumerate"],
                                             env=env, cwd=ROOT, text=True))
    if live != read(ROOT / "env/device_mapping.json")["devices"]:
        raise ValueError("HIP inventory differs from saved PCI mapping")
    save(out / "inventory.json", live)
    os.sched_setaffinity(0, config["cpu"])
    save(out / "environment.json", {"git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,cwd=ROOT).strip(),
         "versions": base["runtime"], "cpu": sorted(os.sched_getaffinity(0)), "pci": config["pci"],
         "toolchain": base.get("toolchain"), "environment_id":base["environment_id"],
         "runner_hash":base["runner_hash"], "timing_protocol_id":base["timing_protocol_id"],
         "tolerance":base["tolerance_record"], "script_sha256":digest(Path(__file__))})
    def pair(tag, other):
        raw = run_stage(out, tag, "runner.compare", ["--experiment", "source-bundle", "--shape-id", shape,
                        "--baseline-report", str(paths["parent"]), "--candidate-report", str(paths[other])], config, live)
        if raw["device"]["pci_bus_id"] != config["pci"] or raw["correctness"]["status"] != "provisional_pass":
            raise ValueError("Live device or correctness mismatch")
        return comparison_summary({**raw, "full_shape_ids":[shape]})
    aa = pair("aa", "parent")
    gate = noise_gate(aa, policy)
    save(out / "calibration.json", {**gate, "control":aa})
    if not gate["stable"]:
        return {"decision":"unstable", "phase":"aa", "calibration":gate}
    profiles = {}
    for tag in ("parent","candidate"):
        report = run_stage(out, "profile-" + tag, "runner.profile",
                           ["--baseline-report",str(paths[tag]),"--shape-id",shape,"--implementation","candidate","--repeats","20"],
                           config, live)
        if report["device_pci_bus_id"] != config["pci"] or report["shape_id"] != shape or report["status"] != "analyzed":
            raise ValueError("Profile metadata differs from request")
        profiles[tag] = {k:report[k] for k in ("shape","source_hash","input_sha256","profiled_calls",
                          "observed_launch_sequence","launch_configurations","hardware_counters","trace_sha256")}
    windows = []
    for tag in ("screen", "confirm-1", "confirm-2"):
        comparison = pair(tag, "candidate")
        stats = comparison["shapes"][shape]
        speed = stats["speedup"]
        verdict = classify(speed, gate["min_gain"], comparison["max_relative_iqr"], policy["max_relative_iqr"])
        windows.append({"stage":tag,"ratio":speed,"class":verdict,"stats":stats})
    classes = {w["class"] for w in windows}
    return {"decision":classes.pop() if len(classes)==1 else "unstable","calibration":gate,
            "windows":windows,"profiles":profiles,"registered_change":review["patch_sha256"],
            "hypothesis":config["prediction"],"new_candidates":0,"model_calls":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = read(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(args.config, args.output / "config.json")
    try:
        result = run(cfg, args.output)
    except Exception as exc:
        save(args.output / "result.json", {"status":"failed","error":str(exc),"version":VERSION})
        raise
    result.update(version=VERSION, shape_id=cfg["shape_id"], pci=cfg["pci"])
    save(args.output / "result.json", result)
    print(json.dumps({"decision":result["decision"], "output":str(args.output)}))


if __name__ == "__main__":
    main()
