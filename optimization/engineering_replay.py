"""Replay a source device package against a released complete operator call."""
import argparse
import json
from pathlib import Path

from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


def replay(work, package, task, release, pci, seeds, slot, *, cpu=16, memory="4g", maximum_attempts=2):
    from optimization.device_worker import container, run_container
    work, package, release = map(Path, (work, package, release))
    index = json.loads(release.read_bytes())
    catalog = ROOT / index["contracts"][task]["shape_comparisons"]
    assert digest(catalog) == index["files"][str(catalog.relative_to(ROOT))]
    rows = json.loads(catalog.read_bytes())["tasks"][task]
    cases = json.loads(package.read_bytes())["cases"]
    spec = {"task": task, "pci": pci, "seeds": seeds, "package_sha256": digest(package),
            "release_sha256": digest(release), "tolerance": rows["tolerance"]}
    spec_path = work / "spec.json"
    work.mkdir(parents=True, exist_ok=True)
    if spec_path.exists():
        if json.loads(spec_path.read_bytes()) != spec:
            raise ValueError("replay inputs changed")
    else:
        save(spec_path, spec)
    result = work / "published/checks.json"
    if result.exists():
        return result
    executions = [work, *(work / f"attempt-{n}" for n in range(2, maximum_attempts + 1))]
    execution = next((p for p in executions if not (p / "container.cid").exists()), None)
    if execution is None:
        raise RuntimeError("replay attempt budget exhausted")
    command, bind = container(execution, memory=memory)
    save(execution / "resources.json", {"memory": memory, "cpu": cpu})
    command.extend(["--cpuset-cpus", str(cpu), "--env", f"PYTHONPATH={ROOT}"])
    for source, target in ((spec_path, "/spec.json"), (package, "/bundle.json"),
                           (release, "/release.json"), (catalog, catalog),
                           (ROOT / "tasks" / task, ROOT / "tasks" / task),
                           (ROOT / "tasks/task_catalog.json", ROOT / "tasks/task_catalog.json")):
        bind(source, target)
    for artifact in {rows["rows"][key]["artifact"] for key in cases} - {None}:
        assert digest(ROOT / artifact) == index["files"][artifact]
        bind(ROOT / artifact, ROOT / artifact)
    result.parent.mkdir(exist_ok=True)
    bind(result.parent, "/published", readonly=False)
    run_container(execution, command, ["-m", "optimization.engineering_replay", "--worker"], 240, slot)
    return result


def worker():
    import math
    import torch
    from optimization import release_dispatch
    from runner.device import verify_assigned_device
    from runner.device_package import LaunchGraph, prepare_launch
    from runner.task_registry import get_task_adapter
    from runner.workload_measure import normal_pair
    from runner.workload_protocol import noise_gate

    spec = json.loads(Path("/spec.json").read_bytes())
    assert verify_assigned_device()["pci_bus_id"] == spec["pci"]
    assert digest(Path("/bundle.json")) == spec["package_sha256"]
    assert digest(Path("/release.json")) == spec["release_sha256"]
    release_dispatch.MANIFEST = Path("/release.json")
    task = get_task_adapter(spec["task"]).task
    manifest = json.loads((task.directory / "cases.json").read_bytes())
    patterns = ["uniform", *dict.fromkeys(row["pattern"] for row in manifest["specials"]), "offset"]
    if task.key == "layernorm_compat_v1":
        patterns.append("near_constant")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    results = {}
    with torch.inference_mode():
        for key, case in json.loads(Path("/bundle.json").read_bytes())["cases"].items():
            launch = prepare_launch(LaunchGraph(case["graph"], case["io"]))
            geometry = dict(zip(task.dimensions, case["shape"]))
            checks = []
            for seed in spec["seeds"]:
                for pattern in patterns:
                    row = {**geometry, "seed": seed,
                           "pattern": "uniform" if pattern in ("offset", "near_constant") else pattern}
                    inputs = tuple(x.cuda() for x in task.reference.make_inputs(row))
                    if pattern == "offset":
                        inputs = tuple(torch.cat((x.new_zeros(1), x.flatten()))[1:].view(x.shape) for x in inputs)
                    if pattern == "near_constant":
                        inputs[0].fill_(1)
                        inputs[0][:, -1] = 1.001
                    before = tuple(x.clone() for x in inputs)
                    shape = task.output_shape(inputs)
                    guard = inputs[0].new_full((math.prod(shape) + 18,), 37, dtype=getattr(torch, task.output_dtype))
                    out = guard[9:-9].view(shape)
                    out.fill_(float("nan"))
                    launch(*inputs, out)
                    want = task.reference.reference(*inputs)
                    published = release_dispatch.prepare(task.key, *inputs)
                    tol = {name: spec["tolerance"][name] for name in ("atol", "rtol")}
                    values = all(torch.allclose(y.float(), want.float(), **tol) for y in (out, published()))
                    intact = all(torch.equal(x, old) for x, old in zip(inputs, before))
                    intact = intact and bool((guard[:9] == 37).all() and (guard[-9:] == 37).all())
                    checks.append({"seed": seed, "pattern": pattern, "values": values, "guard_and_input": intact})
                    if pattern == "uniform":
                        timed = inputs
            result = {"checks": checks}
            if all(c["values"] and c["guard_and_input"] for c in checks):
                published = release_dispatch.prepare(task.key, *timed)
                def custom():
                    output = torch.empty(task.output_shape(timed), dtype=getattr(torch, task.output_dtype), device=timed[0].device)
                    launch(*timed, output)
                    return output
                controls = [normal_pair(published, published) for _ in range(2)]
                threshold = max(.03, 3 * max(max(c["speedup"], 1 / c["speedup"]) - 1 for c in controls))
                result.update(controls=controls, gate=noise_gate(controls), threshold=threshold,
                              pair=normal_pair(published, custom))
            results[key] = result
    save(Path("/published/checks.json"), results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.parse_args()
    worker()
