"""Freeze a development panel, measure alternatives, then lock one cross-width policy."""
import argparse
import math
from pathlib import Path
import time

from agent.reduce_holdout import check_package
from agent.reduce_search import check_baseline, read
from agent.source_scoring import bound, receipt
from analysis.reduce_resources import compiled_resources
from optimization.candidates import CandidateStore
from optimization.device_worker import compile_package, container, run_container
from optimization.isolation import IMAGE
from optimization.jobs import device_slot
from optimization.reduce_panel import summary
from optimization.reduce_width import BUCKETS, FAMILIES, PANELS, audit, geometry, materialize, select
from optimization.shape_gates import assess_windows
from runner.contract import ROOT
from runner.device import verify_assigned_device
from runner.observation import digest
from runner.process import save

FILES = ("agent/reduce_width.py", "agent/reduce_search.py", "agent/reduce_holdout.py",
         "optimization/reduce_width.py", "optimization/reduce_program.py", "optimization/reduce_schedule.py",
         "optimization/reduce_variants.py", "optimization/reduce_panel.py", "optimization/shape_gates.py",
         "optimization/device_worker.py", "optimization/device_export.py", "analysis/reduce_resources.py",
         "runner/timing.py", "runner/reduce_quality.py", "runner/device_package.py", "runner/device_pool.py",
         "hardware/hardware.json", "configs/source_optimization.json")
WINDOWS = ("control-1", "control-2", "screen", "confirm-1", "confirm-2")


def plan(start):
    record = read(start)
    baseline, pkg = check_baseline(record)
    hardware = read(ROOT/"hardware/hardware.json")
    props = hardware["hip_properties"]
    if (hardware["device"] != baseline["device"] or props["wavefront_size"] != 64
            or props["pci_bus_id"] != record["pci"] or props["compute_units"] != 80
            or not props["arch"].startswith("gfx936:") or baseline["plan"] != {"block": 256, "threads": 128}
            or not baseline.get("launch_binding")):
        raise ValueError("expected the prepared BW1000 baseline")
    shapes = [k for panel in PANELS for k in geometry(panel)]
    if len(set(shapes)) != 18 or set(shapes) & pkg["cases"].keys():
        raise ValueError("overlap with registered or development shapes")
    return dict(version=1, g0=record["candidate"], start=receipt(start), hardware=props,
                files=[receipt(ROOT/name) for name in FILES], image=IMAGE, cpu=16,
                panels={p: geometry(p) for p in PANELS}, families=list(FAMILIES),
                source="synthetic width and row probes, production frequency unknown",
                retry="one independent repeat for unstable pairs only", windows=list(WINDOWS),
                replay=dict(budget=2, fixed=["group", "wave"], random_seed=42,
                            arms=["fixed", "random", "model_wall", "model_hardware"]),
                formal_performance_eligible=False)


def context(root):
    frozen = read(root/"plan.json")
    start = bound(frozen["start"])
    if frozen != plan(start):
        raise ValueError("frozen plan changed")
    baseline, _ = check_baseline(read(start))
    if verify_assigned_device() != baseline["device"]:
        raise ValueError("unexpected device")
    return baseline, frozen["hardware"]


def build(root, panel, baseline, hardware, slot):
    out = root/panel
    out.mkdir()
    cases = geometry(panel)
    cu = hardware["compute_units"]
    if panel == "dev":
        policies = {f: dict.fromkeys(BUCKETS, f) for f in FAMILIES}
    else:
        locked = read(root/"locked.json")
        if locked != selection(root, cu):
            raise ValueError("width policy changed")
        policies = {"selected": locked["policy"]}
    store = CandidateStore()
    packages, evidence = {}, {}
    for name in ["g0", *policies]:
        folder = out/name
        folder.mkdir()
        started = time.monotonic()
        source = (store.load(baseline["source_candidate_id"]) if name == "g0"
                  else materialize(store, baseline, policies[name], cu))
        path = compile_package(folder/"compile", source, baseline, 300, slot, cases=cases)
        packages[name] = path
        data = read(path)
        if data["manifest"] != source.manifest_sha256 or data["plan"] != baseline["plan"] or data["image"] != IMAGE:
            raise ValueError("unbound compiler output")
        routes = audit(read(packages["g0"])["cases"], data["cases"], cases,
                       policies.get(name, {}), cu)
        resources = {k: compiled_resources(c, hardware) for k, c in data["cases"].items()}
        compiled = time.monotonic() - started
        quality = check_package(folder/"check", cases, source.id, baseline, slot, path)
        evidence[name] = dict(package=receipt(path), source=source.id, launch=routes,
                              resources=resources, quality=quality, compile_seconds=compiled,
                              cache_hit=not (folder/"compile/request.json").exists(),
                              total_seconds=time.monotonic()-started)
        save(folder/"evidence.json", evidence[name])
        print(panel, name, source.id[:12], "all checks passed:", quality["passed"], flush=True)
    save(out/"build.json", dict(plan=receipt(root/"plan.json"), packages=evidence,
                              lock=None if panel == "dev" else receipt(root/"locked.json")))


def process(folder, baseline, paths, targets, pairs, slot):
    output = folder/"output"
    output.mkdir(parents=True)
    req = dict(packages=list(paths), targets=targets, pairs=pairs)
    save(folder/"request.json", req)
    cmd, bind = container(folder, memory="12g")
    for k, path in paths.items():
        bind(path, f"/{k}.json")
    bind(folder/"request.json", "/request.json")
    bind(output, "/out", readonly=False)
    run_container(folder, cmd+["--cpuset-cpus", "16"], ["-m", "optimization.reduce_width"], 240, slot)
    path = output/"result.json"
    data = read(path)
    if (data["device"] != baseline["device"] or data["launch"] != baseline["launch_binding"]
            or data["packages"] != {k: digest(p) for k, p in paths.items()}
            or set(data["records"]) != set(targets)):
        raise ValueError("unbound width worker")
    for k, row in data["records"].items():
        if set(row["checks"]) != set(targets[k]) or set(row["timing"]) != set(pairs.get(k, {})):
            raise ValueError("missing checks or timing")
    return data["records"], receipt(path)


def quality_mask(evidence, cases):
    masks, fingerprints = {}, {}
    for name, item in evidence.items():
        report = read(bound(item["quality"]["report"]))
        if report["package_sha256"] != item["package"]["sha256"]:
            raise ValueError("quality package changed")
        mask = dict.fromkeys(cases, True)
        for check in report["checks"]:
            key = check["shape"]
            mask[key] &= (check["passed"] is True and check["cpu32_bad"] == check["second_cpu32_bad"] == 0)
            pattern = (key, check["pattern"])
            if fingerprints.setdefault(pattern, check["input_sha256"]) != check["input_sha256"]:
                raise ValueError("different quality inputs")
        masks[name] = mask
    return masks


def calibration(series, key):
    noise = []
    for run in series:
        item = run["summary"]["shapes"][key]
        ratio = item["speedup"]
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("invalid calibration")
        noise.append(max(ratio, 1/ratio) - 1)
    return max(.03, 3*max(noise))


def compete(evidence, masks, probes, panel):
    comparisons, outcomes = {}, {}
    for name, item in evidence.items():
        if name == "g0":
            continue
        outcomes[name] = {}
        for key, probe in probes.items():
            def valid(side):
                return masks[side][key] and probe["checks"][side]
            if not valid(name):
                status = "quality_failed"
            elif item["launch"][key]["mechanism"] == "fallback":
                status = "fallback"
            elif not valid("g0"):
                status = "invalid_g0"
            else:
                comparisons.setdefault(key, {})[name] = ["g0", name]
                continue
            outcomes[name][key] = {"status": status}
    if panel != "dev":
        for key, probe in probes.items():
            if masks["selected"][key] and probe["checks"]["selected"] and probe["checks"]["torch"]:
                comparisons.setdefault(key, {})["pytorch"] = ["torch", "selected"]
    return comparisons, outcomes


def measure(root, panel, baseline, slot, repeat=False):
    folder = root/panel
    manifest = read(folder/"build.json")
    if (manifest["plan"] != receipt(root/"plan.json")
            or (panel != "dev" and manifest["lock"] != receipt(root/"locked.json"))):
        raise ValueError("stale build")
    evidence = manifest["packages"]
    paths = {k: bound(v["package"]) for k, v in evidence.items()}
    masks = quality_mask(evidence, geometry(panel))
    out = folder/("repeat" if repeat else "first")
    out.mkdir()
    targets = {k: list(paths)+([] if panel == "dev" else ["torch"]) for k in geometry(panel)}
    probes, probe_ref = process(out/"probe", baseline, paths, targets, {}, slot)
    pairs, outcomes = compete(evidence, masks, probes, panel)
    if repeat:
        previous = read(folder/"first/result.json")
        if previous["build"] != receipt(folder/"build.json") or previous["pairs"] != pairs:
            raise ValueError("cannot change eligible pairs")
        pairs = {k: {n: p for n, p in row.items() if previous["outcomes"][n][k]["status"] == "unstable"}
                 for k, row in pairs.items()}
        pairs = {k: v for k, v in pairs.items() if v}
        if not pairs:
            raise ValueError("no unstable pairs")
        outcomes = previous["outcomes"]
    save(out/"eligible.json", pairs)
    runs = {(key, name): [] for key in pairs for name in pairs[key]}
    if runs:
        for label in WINDOWS:
            planned = {k: {n: [a, a if label.startswith("control") else b] for n, (a, b) in row.items()}
                       for k, row in pairs.items()}
            active = {k: sorted({side for pair in row.values() for side in pair}) for k, row in planned.items()}
            records, ref = process(out/label, baseline, paths, active, planned, slot)
            for (key, name), series in runs.items():
                if records[key]["input_sha256"] != probes[key]["input_sha256"]:
                    raise ValueError("timing input changed")
                data = records[key]["timing"][name]
                stats = summary({"timing": {key: data}}, [key])
                series.append(dict(label=label, report=ref, summary=stats))
            if label == "control-2":
                save(out/"calibration.json", {f"{k}/{n}": calibration(series, k)
                                              for (k, n), series in runs.items()})
    for (key, name), series in runs.items():
        decision = assess_windows(series, [key])
        if max(g["min_gain"] for g in decision["gates"]) != read(out/"calibration.json")[f"{key}/{name}"]:
            raise ValueError("changed noise threshold")
        outcomes.setdefault(name, {})[key] = dict(**decision["shapes"][key], gates=decision["gates"],
                                                 runs=series)
    save(out/"result.json", dict(build=receipt(folder/"build.json"), probe=probe_ref, pairs=pairs,
                                 outcomes=outcomes, formal_performance_eligible=False))
    print({n: {k: r["status"] for k, r in rows.items()} for n, rows in outcomes.items()})


def selection(root, cu):
    folder = root/"dev"
    result = folder/"repeat/result.json"
    if not result.exists():
        result = folder/"first/result.json"
    run = read(result)
    if run["build"] != receipt(folder/"build.json") or read(bound(run["build"]))["plan"] != receipt(root/"plan.json"):
        raise ValueError("unbound development measurements")
    policy, reasons = select(run["outcomes"], cu)
    return dict(policy=policy, reasons=reasons, development=receipt(result), plan=receipt(root/"plan.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["freeze", "build", "measure", "repeat", "lock"])
    parser.add_argument("--start", type=Path)
    parser.add_argument("--panel", choices=list(PANELS), default="dev")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "freeze":
        root.mkdir(parents=True)
        save(root/"plan.json", plan(args.start.resolve()))
        print(digest(root/"plan.json"))
        return
    baseline, hardware = context(root)
    if args.stage == "lock":
        if (root/"locked.json").exists():
            raise ValueError("already locked")
        locked = selection(root, hardware["compute_units"])
        save(root/"locked.json", locked)
        print(locked["policy"])
        return
    if args.panel == "dev" and (root/"locked.json").exists():
        raise ValueError("development closed")
    with device_slot(wait_seconds=60) as slot:
        if args.stage == "build":
            build(root, args.panel, baseline, hardware, slot)
        else:
            measure(root, args.panel, baseline, slot, args.stage == "repeat")


if __name__ == "__main__":
    main()
