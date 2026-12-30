"""Budgeted family challengers with Gate 0–2 prechecks, selection and a fresh confirmation."""
from __future__ import annotations

import argparse
from pathlib import Path

from optimization.hip_gfx936_library import make_mmac_gemm_v2_hip
from optimization.hip_multishape import HIPRegimeVariant, partition_task_shapes
from scripts.confirm_qwen_stability import key, measure, reconstruct, route
from scripts.run_qwen_matrix import choose, compare, evaluate_pair, shape_ids
from scripts.run_qwen_stability import (
    SPEC, check_scan, digest, engine_for, import_bundle, read, require, save,
)

FUSED = "matmul_bias_silu_v1"
REDUCE = "reduce_sum_v1"
FUSED_ID = "32c5a95e0eeab6a466a8099a21ba5d5391142b9a209d48adda1b70f65f89af00"
SPLITS = tuple({"parent_regime": r, "child_regime": r + "_deep", "expr": "K",
                "op": ">", "threshold": 1024} for r in ("wide_long_k", "tall_long_k"))
FUSED_OPTIONS = ("half128", "half64", "ping128")


def fuse_variant(name, rid):
    require(name in FUSED_OPTIONS and rid in {s["child_regime"] for s in SPLITS}, "wrong family")
    args = (dict(precision="f32_mmac_lds_f16", bm=128 if name == "half128" else 64, bk=32)
            if name != "ping128" else
            dict(precision="f32_mmac", bm=128, bk=16, pad_a=2, pad_b=2,
                 pipeline="double_buffer", b_layout="transposed_vec2"))
    k = make_mmac_gemm_v2_hip(symbol=f"qw_{rid}_{name}", bn=128, wm=4, wn=4,
                             fused_epilogue="bias_silu_dual_round", **args)
    require("hlk_dual_round_bias_silu_f16" in k.hip_source, "missing dual rounding")
    return HIPRegimeVariant(rid, k.hip_source, k.launch_spec, k.primitive_id)


def fused_plan(engine, rows):
    entry = import_bundle(FUSED, "parent", engine.store)
    require(entry["id"] == FUSED_ID and not entry["splits"], "unexpected frozen parent")
    parent = reconstruct(FUSED, entry, engine.store)
    groups = partition_task_shapes(FUSED, rows, custom_splits=SPLITS)
    targets = {s["child_regime"]: groups[s["child_regime"]] for s in SPLITS}
    options = {name: {rid: fuse_variant(name, rid) for rid in targets} for name in FUSED_OPTIONS}
    return parent, targets, options, SPLITS


def assemble(parent, groups, selected, rows, splits):
    candidate = parent
    expected = {}
    for rid, v in selected.items():
        require(v.regime_id == rid, "wrong target")
        candidate = candidate.with_variant(v, extra_splits=[s for s in splits if s["child_regime"] == rid])
        for r in groups[rid]:
            require(r["shape_id"] not in expected and key(route(parent, r)) != key(v),
                    "overlap or duplicate")
            expected[r["shape_id"]] = v
    for row in rows:
        target = expected.get(row["shape_id"], route(parent, row))
        require(key(route(candidate, row)) == key(target), "unexpected family mapping")
    return candidate


def pick(verdicts, groups):
    result = {}
    for rid in groups:
        relevant = {n: v for n, v in verdicts.items() if rid in v["regimes"]}
        result.update(choose(relevant, [rid]))
    return result


def experiment(task, out):
    engine, rows = engine_for(task, out)
    if task == FUSED:
        parent, groups, options, splits = fused_plan(engine, rows)
        driver = Path(__file__)
    else:
        from scripts.qwen_fast_reduce import reduction_plan
        parent, groups, options, splits = reduction_plan(engine, rows)
        driver = Path(reduction_plan.__code__.co_filename)
    parent_id = engine.register_portfolio(parent)
    save(out / "plan.json", {"task": task, "parent": parent_id, "groups": shape_ids(groups),
         "splits": splits, "options": list(options), "script_sha256": digest(Path(__file__)),
         "builder_sha256": digest(driver), "formal_performance_eligible": False,
         "variants": {name: {rid: {"source": v.source_sha256, "launch": v.launch_spec.to_dict()}
                             for rid, v in variants.items()} for name, variants in options.items()}})
    reference = measure(engine, parent, SPEC, out / "parent")
    require(reference["id"] == parent_id, "different measured parent")
    save(out / "reference.json", reference)
    results = {}
    for name, variants in options.items():
        print("begin", name, flush=True)
        p = out / name
        p.mkdir()
        passed, checks = {}, {}
        for rid, v in variants.items():
            gate = engine.validate_generated_c0(task_key=task, rows=groups[rid], variant=v,
                                                work_dir=p / "validation" / rid)
            checks[rid] = {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                           "diagnostic": gate.diagnostic[:400], "source": v.source_sha256}
            print(name, rid, checks[rid]["stage"], flush=True)
            if gate.passed:
                passed[rid] = v
        save(p / "gates.json", checks)
        if not passed:
            continue
        candidate = assemble(parent, groups, passed, rows, splits)
        measurement = measure(engine, candidate, SPEC, p / "mixed")
        save(p / "main.json", measurement)
        ids = shape_ids({k: groups[k] for k in passed})
        results[name] = compare(engine, p, parent_id, measurement["id"], ids)
        check_scan(p)
    selection = pick(results, groups)
    save(out / "selection.json", selection)
    print("locked", selection, flush=True)
    eligible = False
    if selection:
        selected = {rid: options[name][rid] for rid, name in selection.items()}
        final = assemble(parent, groups, selected, rows, splits)
        confirm = out / "confirmation"
        confirm.mkdir()
        target = shape_ids({k: groups[k] for k in selection})
        result = evaluate_pair(engine, parent, final, target, confirm, holdout=True)
        eligible = result["whole_task_eligible"]
    save(out / "result.json", {"status": "confirmed" if eligible else "retain_parent",
         "selection": selection, "formal_performance_eligible": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(FUSED, REDUCE))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        experiment(args.task, directory)
    finally:
        check_scan(directory)
