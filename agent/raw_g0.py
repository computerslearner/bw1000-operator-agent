"""Read-only handoff of study starts. No import or execution of generated Python."""
import ast
import hashlib
from pathlib import Path

PANEL = ("tail-1", "fused-tail-1", "wide-1", "tail-3", "fused-tail-2", "wide-2")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def inspect_source(data):
    tree = ast.parse(data)
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    index = {n.name: n for n in defs}
    if len(index) != len(defs) or "build" not in index:
        raise ValueError("missing or ambiguous build")
    # Follow only named functions and literal dispatch values. Never evaluate the AST.
    pending = ["build"]
    seen = set()
    kernels = []
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        fn = index[name]
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id in index:
                pending.append(node.id)
            if isinstance(node, ast.FunctionDef) and any(
                ast.unparse(d) == "T.prim_func" for d in node.decorator_list
            ):
                kernels.append((name, node))
    route = "rewrite_only"
    core = None
    if len(kernels) == 1:
        owner, node = kernels[0]
        route = "inline" if owner == "build" else "helper"
        core = ast.get_source_segment(data.decode(), node)
    calls = [ast.unparse(n.func) for _, fn in kernels for n in ast.walk(fn)
             if isinstance(n, ast.Call)]
    return dict(source_sha256=digest(data), route=route, functions=sorted(seen),
                kernels=[f"{owner}.{fn.name}" for owner, fn in kernels],
                core_sha256=digest(core.encode()) if core else None,
                structure={op: calls.count("T." + op) for op in
                           ("gemm", "alloc_shared", "Pipelined", "serial", "Parallel")})


def audit(study):
    from agent.study_starts import schedule
    from agent.generation import read
    from agent.source_scoring import bound, receipt
    from agent.schedule_search import fingerprints
    from agent.matrix_sweep import source
    from agent.exploration import context
    from optimization.device_worker import CACHE

    plan = read(study / "plan.json")
    rows = {}
    for item, expected in zip(plan["starts"], schedule(), strict=True):
        if any(item[k] != v for k, v in expected.items()):
            raise ValueError("unexpected schedule")
        key = item["key"]
        name = f"{key}-{item['index']}"
        folder = study / name
        ready = read(folder / "result.json")
        generation = read(bound(ready["generation"]))
        baseline = read(bound(ready["baseline"]))
        basis = read(folder / "search/basis.json")
        report = read(bound(basis["g0_report"]))
        cid = basis["g0"]
        t, _, _, _ = context(bound(plan["release"]), key)
        data = Path(report["source_path"]).read_bytes()
        if (ready["status"] != "ready" or generation["id"] != item["run"]
                or generation["origin"] != "model" or report["task_key"] != item["task"]
                or cid != baseline["candidate"] or cid != report["source_candidate_id"]
                or report["status"] != "provisional_pass" or digest(data) != report["source_hash"]
                or source(t, cid).encode() != data):
            raise ValueError("source binding failed: " + name)
        pkg, = [p for p in CACHE.glob("*/" + cid + ".json")
                if receipt(p)["sha256"] == report["device_packages"][cid]]
        graphs = fingerprints(read(pkg)["cases"], t.dims)
        if len(graphs) != 10 or any(graphs[k] != basis["graphs"][k] for k in graphs if k != t.target):
            raise ValueError("historical shape mismatch")
        rows[name] = dict(inspect_source(data), candidate=cid, graphs=graphs,
                          report=basis["g0_report"], key=key, target=t.target,
                          dims=list(t.dims[t.target]), device_package=receipt(pkg))
    for a, b in zip(PANEL[:3], PANEL[3:]):
        x, y = rows[a], rows[b]
        if (x["structure"] == y["structure"] or x["graphs"][x["target"]] == y["graphs"][y["target"]]
                or not x["core_sha256"] or not y["core_sha256"]):
            raise ValueError("unqualified pair: " + a)
    return dict(starts=rows, panel=list(PANEL), release=plan["release"],
                study=receipt(study / "plan.json"), formal_performance_eligible=False)


if __name__ == "__main__":
    import argparse
    from agent.matrix_sweep import freeze
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    report = audit(args.study.resolve())
    freeze(args.out.resolve(), report)
    for name, row in report["starts"].items():
        print(name, row["route"], row["graphs"][row["target"]][:12])
