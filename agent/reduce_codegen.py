"""Inspect gfx936 code objects for the frozen development panel without attaching a GPU."""
import argparse
import json
from pathlib import Path


def offline_command(command):
    """Remove all device mounts from the existing isolated compiler command."""
    kept = []
    args = iter(command)
    for arg in args:
        if arg == "--device":
            next(args)
        elif arg.startswith("--device") or "/dev/kfd" in arg or "/dev/dri" in arg:
            raise ValueError("unexpected device option")
        else:
            kept.append(arg)
    if "--network=none" not in kept or "--read-only" not in kept:
        raise ValueError("expected isolated compiler")
    command[:] = kept


def worker():
    from types import SimpleNamespace
    import tilelang
    from tilelang import tvm
    from tilelang.engine.lower import lower
    from optimization.device_export import export
    if Path("/dev/kfd").exists() or Path("/dev/dri").exists():
        raise RuntimeError("offline compilation must have no devices")
    sources = []

    def lower_only(prim, target):
        with tvm.target.Target(target) as selected:
            artifact = lower(prim, target=selected, enable_device_compile=True)
        sources.append(artifact.kernel_source)
        return SimpleNamespace(adapter=artifact, prim_func=prim, get_kernel_source=lambda: artifact.kernel_source)

    tilelang.compile = lower_only
    request = json.loads(Path("/request.json").read_bytes())
    arch = request.pop("offline_arch", None)
    if arch is not None:
        import torch
        if arch.split(":")[0] != "gfx936":
            raise ValueError("unexpected offline architecture")
        def target_properties(index):
            if index != 0:
                raise ValueError("only one offline target")
            return SimpleNamespace(gcnArchName=arch)
        torch.cuda.get_device_properties = target_properties
    graphs = export(request)
    print("STATIC="+json.dumps(dict(graphs=graphs, hip=sources)))


def run(root, out):
    from agent.reduce_search import check_baseline, read
    from agent.reduce_width import plan
    from agent.source_scoring import bound, receipt
    from analysis.reduce_resources import compiled_resources
    from optimization.candidates import CandidateStore
    from optimization.device_worker import container, run_container
    from optimization.jobs import device_slot
    from optimization.reduce_width import BUCKETS, FAMILIES, audit, geometry, materialize
    from runner.contract import ROOT
    from runner.device_package import checked_graph
    from runner.process import save

    frozen = read(root/"plan.json")
    start = bound(frozen["start"])
    if frozen != plan(start):
        raise ValueError("plan changed")
    base, _ = check_baseline(read(start))
    props = frozen["hardware"]
    cu = props["compute_units"]
    cases = geometry("dev")
    store = CandidateStore()
    out.mkdir()
    result = {}
    with device_slot(wait_seconds=60) as slot:
        for family in ("g0", *FAMILIES):
            policy = dict.fromkeys(BUCKETS, family)
            candidate = (store.load(base["source_candidate_id"]) if family == "g0"
                         else materialize(store, base, policy, cu))
            folder = out/family
            command, bind = container(folder, memory="10g")
            offline_command(command)
            command.extend(["--env", f"PYTHONPATH={ROOT}"])
            request = folder/"request.json"
            save(request, dict(entry=candidate.manifest["entry"], cases=list(cases.values()), plan=base["plan"]))
            bind(request, "/request.json")
            bind(candidate.directory/"source", "/candidate")
            bind(Path(__file__).resolve(), "/lower.py")
            log = run_container(folder, command, ["/lower.py", "--worker"], 300, slot)
            record, = [json.loads(line[7:]) for line in log.read_bytes().splitlines() if line.startswith(b"STATIC=")]
            if set(record["graphs"]) != set(cases) or len(record["hip"]) != len(cases):
                raise ValueError("incomplete offline compilation")
            actual = {}
            for k, graph in record["graphs"].items():
                checked_graph(graph, 2)
                actual[k] = dict(cases[k], graph=graph)
            if family == "g0":
                original = actual
            routes = audit(original, actual, cases, policy, cu)
            result[family] = dict(source=candidate.id, manifest=candidate.manifest_sha256,
                                  log=receipt(log), routes=routes,
                                  static={k: compiled_resources(v, props) for k, v in actual.items()})
            print(family, len(actual), flush=True)
    save(out/"result.json", dict(plan=receipt(root/"plan.json"), compiler=receipt(Path(__file__)),
                                 evidence=result, device_executed=False, formal_performance_eligible=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    elif args.root and args.out:
        run(args.root.resolve(), args.out.resolve())
    else:
        parser.error("specify --root and a new --out directory")
