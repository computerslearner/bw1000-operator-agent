"""Repair two rejected long-row launches without reusing their receipts."""
from dataclasses import replace
from pathlib import Path

from optimization.hip_multishape import partition_task_shapes
from scripts.long_reduce import PACKED, TASK
from scripts.long_reduce_layout import WIDE
from scripts.qwen_fast_reduce import vector
from scripts.qwen_portfolios import rebuild
from scripts.run_qwen_families import assemble, pick
from scripts.run_qwen_matrix import compare, evaluate_pair, measure, shape_ids
from scripts.run_qwen_stability import ROOT, SPEC, check_scan, digest, engine_for, require, save

FAMILY = "wide_prioritize_bandwidth"
SPLIT = {"parent_regime": WIDE, "child_regime": FAMILY, "expr": "N", "op": ">=", "threshold": 8192}
OPTIONS = ("eight_rows", "one_row_two_waves")


def variant(mode):
    base = vector(WIDE, 64)
    block, threads, rows = (512, 64, 8) if mode == "eight_rows" else (128, 128, 1)
    symbol = f"bw_long_{mode}"
    src = base.hip_source.replace(base.launch_spec.symbol, symbol).replace(
        "TPR = 64, RPB = 256 / TPR", f"TPR = {threads}, RPB = {rows}")
    return replace(base, hip_source=src, regime_id=FAMILY, primitive_id=mode,
                   launch_spec=replace(base.launch_spec, symbol=symbol, block=(block, 1, 1),
                                       grid_expr=(f"ceildiv(M, {rows})", 1, 1)))


def run(out):
    engine, rows = engine_for(TASK, out)
    parent, _ = rebuild(engine.store, TASK, PACKED)
    groups = {FAMILY: partition_task_shapes(TASK, rows, custom_splits=[SPLIT])[FAMILY]}
    ids = shape_ids(groups)
    require(ids == {FAMILY: ["L04"]}, "changed long-row scope")
    save(out/"plan.json", {"task": TASK, "control": PACKED, "groups": ids, "splits": [SPLIT],
         "driver": digest(Path(__file__)), "options": OPTIONS, "formal_performance_eligible": False})
    old = measure(engine, parent, SPEC, out/"parent")
    save(out/"reference.json", old)
    verdicts = {}
    for mode in OPTIONS:
        folder = out/mode
        folder.mkdir()
        v = variant(mode)
        gate = engine.validate_generated_c0(task_key=TASK, rows=groups[FAMILY], variant=v,
                                            work_dir=folder/"validation"/FAMILY)
        save(folder/"gate.json", {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                                  "source": v.source_sha256, "isa": gate.isa,
                                  "diagnostic": gate.diagnostic[:400]})
        print(mode, gate.failed_stage or "verified", flush=True)
        if gate.passed:
            cand = assemble(parent, groups, {FAMILY: v}, rows, [SPLIT])
            m = measure(engine, cand, SPEC, folder/"mixed")
            save(folder/"main.json", m)
            verdicts[mode] = compare(engine, folder, old["id"], m["id"], ids)
        check_scan(folder)
    selection = pick(verdicts, groups)
    save(out/"selection.json", selection)
    if selection:
        folder = out/"confirmation"
        folder.mkdir()
        cand = assemble(parent, groups, {FAMILY: variant(selection[FAMILY])}, rows, [SPLIT])
        result = evaluate_pair(engine, parent, cand, ids, folder, holdout=True)
        save(out/"result.json", {"all_changed_confirmed": result["whole_task_eligible"],
                                 "formal_performance_eligible": False})


if __name__ == "__main__":
    target = ROOT.parent/"runs"/"bandwidth"
    target.mkdir()
    try:
        run(target)
    finally:
        check_scan(target)
