"""Re-challenge a frozen release with historical matrix branches on one device."""
import argparse
import ast
import difflib
from pathlib import Path

from agent.body_acceptance import start
from agent.generation import read
from agent.inherited_search import confirm, open_trial, pt_pass, verify
from agent.source_scoring import bound, receipt
from agent.v2_suite import final_rows
from optimization.body_edit import route
from optimization.candidates import encode_unified_diff
from optimization.shape_gates import assess_windows
from runner.device import verify_assigned_device
from runner.process import save

RECOVER = {"matmul_bias_silu_v1": ["L01", "L02"], "matmul_v1": ["M03"]}


def graft(source, edits):
    """Prepend literal dispatches, preserving the entire previous fallback."""
    if not edits:
        return source
    entry, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "build"]
    if not entry.args.vararg or entry.args.vararg.arg != "dims":
        raise ValueError("expected frozen variadic release")
    helpers, branches = [], []
    for dims, donor in sorted(edits.items()):
        info = route(donor, dims)
        call = ast.parse(info["call"], mode="eval").body
        if (not info["function"].startswith("_make_") or len(call.args) != 7
                or [ast.unparse(a) for a in call.args[:3]] != ["m", "n", "k"]
                or any(type(ast.literal_eval(a)) is not int for a in call.args[3:])):
            raise ValueError("expected a literal MMAC route")
        name = "_recovered_" + "_".join(map(str, dims))
        if name in source:
            raise ValueError("duplicate route")
        helpers.append(info["code"].replace("def "+info["function"]+"(", "def "+name+"(", 1))
        call.func.id = name
        call.args[:3] = [ast.Starred(value=ast.Name(id="dims", ctx=ast.Load()), ctx=ast.Load())]
        branches.append(f"    if dims == {dims!r}:\n        return {ast.unparse(call)}\n")
    lines = source.splitlines(True)
    lines.insert(entry.body[0].lineno-1, "".join(branches))
    lines.insert(entry.lineno-1, "\n\n".join(helpers)+"\n\n")
    merged = "".join(lines)
    ast.parse(merged)
    return merged


def build(t, old, edits):
    if not edits:
        return old
    src = t.store.load(old).files["generated.py"].decode()
    merged = graft(src, {tuple(t.dims[k]): text for k, text in edits.items()})
    diff = difflib.unified_diff(src.splitlines(True), merged.splitlines(True),
                                fromfile="a/generated.py", tofile="b/generated.py")
    return t.store.apply(t.task, old, encode_unified_diff(diff), shape_spec=t.base["shape_spec"]).id


def prepare(release, task, keys):
    entry = read(release)["tasks"][task]
    t = open_trial(bound(entry["prior"]).parents[1])
    fixed = receipt(t.out/"fixed/result.json")
    data = read(bound(fixed))
    old = entry["final"]
    if (t.task != task or data["arm"] != "fixed" or data["protocol"] != t.protocol
            or entry["g0"] != t.g0 or data["g0"] != t.g0 or t.dims != entry["dims"]
            or t.store.load(old).manifest_sha256 != entry["manifest"]):
        raise ValueError("incompatible parent")
    donor = t.store.load(data["final"]).files["generated.py"].decode()
    graphs = {k: data["graphs"][k] for k in keys if entry["expected"][k] != data["graphs"][k]}
    edits = dict.fromkeys(graphs, donor)
    candidate = build(t, old, edits)
    plan = dict(release=receipt(release), fixed=fixed, old=old, candidate=candidate,
                before=entry["expected"], targets=graphs, code=receipt(Path(__file__)),
                formal_performance_eligible=False)
    return t, plan, edits


def run(t, plan, edits, folder, device):
    t.out, t.pci = folder, device["pci_bus_id"]
    (folder/"admissions").mkdir(parents=True, exist_ok=True)
    path = folder/"plan.json"
    spec = dict(plan, device=device)
    if path.exists() and read(path) != spec:
        raise ValueError("recovery drift")
    if not path.exists():
        save(path, spec)
    if (folder/"result.json").exists():
        return
    start(t, device, folder/"reference")
    old, candidate = plan["old"], plan["candidate"]
    parent, _ = verify(t, folder, old, plan["before"], "release")
    trial, _ = verify(t, folder, candidate, plan["before"] | plan["targets"], "historical")
    pairs = confirm(t, folder/"pair", old, candidate)
    # Each registered geometry is a separate promotion decision.
    decisions = {k: assess_windows(pairs["runs"], [k]) for k in edits}
    winners = [k for k, d in decisions.items() if d["shapes"][k]["status"] == "gain"]
    final = build(t, old, {k: edits[k] for k in winners})
    expected = plan["before"] | {k: plan["targets"][k] for k in winners}
    checks = [verify(t, folder, final, expected, f"final-{i}") for i in range(3)]
    rows = final_rows([data for _, data in checks], list(t.dims), None)
    summary = {k: dict(**decisions[k]["shapes"][k], torch=rows[k]["pytorch"],
                       iqr=rows[k]["pytorch_relative_iqr"], pt_pass=pt_pass(rows[k])) for k in edits}
    save(folder/"result.json", dict(plan=receipt(path), parent=parent, trial=trial, pairs=pairs,
         decisions=decisions, promoted=winners, final=final, graphs=expected, summary=summary,
         checks=[p for p, _ in checks], formal_performance_eligible=False))
    print(t.task, final, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    for name, targets in RECOVER.items():
        trial, plan, edits = prepare(args.release.resolve(), name, targets)
        print(name, plan["candidate"], list(edits), flush=True)
        if not args.prepare and edits:
            device = verify_assigned_device()
            if device["name"] != "BW1000_H":
                raise ValueError("unexpected device")
            run(trial, plan, edits, args.out.resolve()/device["pci_bus_id"].replace(":", "_")/name, device)
