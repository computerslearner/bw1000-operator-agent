"""Predeclared row layouts, tested against a stable packed control."""
from dataclasses import replace
from pathlib import Path

from optimization.hip_multishape import partition_task_shapes
from scripts.long_reduce import PACKED, TASK, variant as compensation_variant
from scripts.qwen_fast_reduce import vector
from scripts.qwen_portfolios import rebuild
from scripts.run_qwen_families import assemble, pick
from scripts.run_qwen_matrix import compare, evaluate_pair, measure, shape_ids
from scripts.run_qwen_stability import ROOT, SPEC, check_scan, digest, engine_for, read, require, save

WIDE, TALL = "wide_aligned", "tall_narrow"
LONG, MANY = "wide_long_row", "tall_1k_row"
SPLITS = (
    {"parent_regime": WIDE, "child_regime": LONG, "expr": "N", "op": ">=", "threshold": 4096},
    {"parent_regime": TALL, "child_regime": MANY, "expr": "N", "op": ">=", "threshold": 1024},
)
LAYOUTS = {"wave2": (128, 64), "wave8": (512, 64), "two_per_row": (256, 128)}


def layout(name):
    block, threads = LAYOUTS[name]
    base = vector(WIDE, 64)
    symbol = f"long_row_{name}"
    src = base.hip_source.replace(base.launch_spec.symbol, symbol).replace(
        "TPR = 64, RPB = 256 / TPR", f"TPR = {threads}, RPB = {block} / TPR")
    return replace(base, regime_id=LONG, hip_source=src, primitive_id=f"vector_{block}_{threads}",
                   launch_spec=replace(base.launch_spec, symbol=symbol, block=(block, 1, 1),
                                       grid_expr=(f"ceildiv(M, {block//threads})", 1, 1)))


def run(out):
    engine, rows = engine_for(TASK, out)
    packed, _ = rebuild(engine.store, TASK, PACKED)
    groups = partition_task_shapes(TASK, rows, custom_splits=SPLITS)
    groups = {k: groups[k] for k in (LONG, MANY)}
    long = {name: {LONG: layout(name)} for name in LAYOUTS}
    late = replace(compensation_variant(TALL, "late"), regime_id=MANY)
    options = {**long, "late_tall": {MANY: late}}
    require(shape_ids(groups) == {LONG: ["L01", "L02", "L04"], MANY: ["L03"]}, "group drift")
    save(out/"plan.json", {"task": TASK, "control": PACKED, "groups": shape_ids(groups),
         "driver": digest(Path(__file__)), "options": list(options), "splits": SPLITS,
         "formal_performance_eligible": False})
    baseline = measure(engine, packed, SPEC, out/"parent")
    save(out/"reference.json", baseline)
    verdicts = {}
    for name, versions in options.items():
        folder = out/name
        folder.mkdir()
        ((family, v),) = versions.items()
        gate = engine.validate_generated_c0(task_key=TASK, rows=groups[family], variant=v,
                                            work_dir=folder/"validation"/family)
        save(folder/"gate.json", {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                                  "source": v.source_sha256, "isa": gate.isa,
                                  "diagnostic": gate.diagnostic[:400]})
        print(name, gate.failed_stage or "verified", flush=True)
        if gate.passed:
            cand = assemble(packed, groups, versions, rows, SPLITS)
            m = measure(engine, cand, SPEC, folder/"mixed")
            save(folder/"main.json", m)
            verdicts[name] = compare(engine, folder, baseline["id"], m["id"], shape_ids({family: groups[family]}))
        check_scan(folder)
    selection = pick(verdicts, groups)
    save(out/"selection.json", selection)
    versions = {group: options[name][group] for group, name in selection.items()}
    if versions:
        confirmation = out/"confirmation"
        confirmation.mkdir()
        candidate = assemble(packed, groups, versions, rows, SPLITS)
        scopes = shape_ids({k: groups[k] for k in versions})
        verdict = evaluate_pair(engine, packed, candidate, scopes, confirmation, holdout=True)
        save(out/"result.json", {"all_changed_confirmed": verdict["whole_task_eligible"],
                                 "formal_performance_eligible": False})


if __name__ == "__main__":
    target = ROOT.parent/"runs"/"layouts"
    target.mkdir()
    try:
        run(target)
    finally:
        check_scan(target)
