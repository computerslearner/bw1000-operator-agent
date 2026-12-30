"""Test the 512-thread remaps only on the previous scratch-spilling fused tile."""
from __future__ import annotations

import argparse
from pathlib import Path

from optimization.candidates import CandidateStore
from optimization.hip_gfx936_library import make_mmac_gemm_v2_hip
from optimization.hip_multishape import HIPRegimeVariant, partition_task_shapes
from scripts.confirm_qwen_stability import measure
from scripts.qwen_portfolios import rebuild
from scripts.run_qwen_families import FUSED, SPLITS, assemble, pick
from scripts.run_qwen_matrix import compare, evaluate_pair, shape_ids
from scripts.run_qwen_stability import ROOT, SPEC, check_scan, digest, engine_for, read, require, save

PARENT_ID = "937f8906ee6f2fc725602135a68242441e1cdd02029e60a3253b87ad453efeea"
PROFILE = "1f99ebc3fc2d1ef3c8de295abdf16b6f128e485aa678ef5e3b65acf88e8a1cbb"
REMAPS = {"waves24": (2, 4), "waves42": (4, 2)}


def resources_ok(isa):
    return bool(isa and isa.get("v_mmac_f32_count", 0) > 0 and isa.get("vgpr_count", 0) > 0
                and isa.get("scratch_spill_bytes") == 0 and isa.get("vgpr_spill_count") == 0)


def remap(name, rid):
    wm, wn = REMAPS[name]
    kernel = make_mmac_gemm_v2_hip(symbol=f"qw_{rid}_{name}", precision="f32_mmac_lds_f16",
                                   bm=128, bn=128, bk=32, wm=wm, wn=wn, fused_epilogue="bias_silu_dual_round")
    require(kernel.launch_spec.block == (512, 1, 1), "not a 512-thread launch")
    return HIPRegimeVariant(rid, kernel.hip_source, kernel.launch_spec, kernel.primitive_id)


def run(out):
    previous = ROOT.parent / "runs/fused/readings/readout.json"
    require(digest(previous) == PROFILE, "wrong prior measurements")
    old = read(previous)
    require(old["confirmation/mixed"]["candidate_id"] == PARENT_ID, "wrong prior bundle")
    parent, _ = rebuild(CandidateStore(), FUSED, PARENT_ID)
    engine, rows = engine_for(FUSED, out)
    families = partition_task_shapes(FUSED, rows, custom_splits=SPLITS)
    groups = {s["child_regime"]: families[s["child_regime"]] for s in SPLITS}
    for ids in shape_ids(groups).values():
        require(len(ids) == 1, "each static report must cover the complete group")
        prior = old["half128/mixed"]["shapes"][ids[0]]["isa"]
        require(prior["scratch_spill_bytes"] > 0 and prior["vgpr_spill_count"] > 0, "no spill")
    options = {k: {rid: remap(k, rid) for rid in groups} for k in REMAPS}
    save(out / "plan.json", {"task": FUSED, "parent": PARENT_ID, "groups": shape_ids(groups),
         "profile_sha256": PROFILE, "options": list(REMAPS), "script_sha256": digest(Path(__file__)),
         "formal_performance_eligible": False,
         "variants": {k: {r: {"source": v.source_sha256, "launch": v.launch_spec.to_dict()}
                          for r, v in variants.items()} for k, variants in options.items()}})
    verdicts = {}
    for name, variants in options.items():
        p = out / name
        p.mkdir()
        passed, checks = {}, {}
        for rid, v in variants.items():
            gate = engine.validate_generated_c0(task_key=FUSED, rows=groups[rid], variant=v,
                                                work_dir=p / "validation" / rid)
            ok = gate.passed and resources_ok(gate.isa)
            checks[rid] = {"passed": ok, "stage": gate.failed_stage or ("verified" if ok else "resources"),
                           "source": v.source_sha256, "isa": gate.isa, "diagnostic": gate.diagnostic[:400]}
            print(name, rid, checks[rid]["stage"], flush=True)
            if ok:
                passed[rid] = v
        save(p / "gates.json", checks)
        if not passed:
            continue
        if not verdicts:
            reference = measure(engine, parent, SPEC, out / "parent")
            require(reference["id"] == PARENT_ID, "different baseline")
            save(out / "reference.json", reference)
        candidate = assemble(parent, groups, passed, rows, SPLITS)
        measurement = measure(engine, candidate, SPEC, p / "mixed")
        save(p / "main.json", measurement)
        targets = shape_ids({rid: groups[rid] for rid in passed})
        verdicts[name] = compare(engine, p, PARENT_ID, measurement["id"], targets)
        check_scan(p)
    choice = pick(verdicts, groups)
    save(out / "selection.json", choice)
    approved = False
    if choice:
        final = assemble(parent, groups, {rid: options[name][rid] for rid, name in choice.items()}, rows, SPLITS)
        confirm = out / "confirmation"
        confirm.mkdir()
        scopes = shape_ids({rid: groups[rid] for rid in choice})
        approved = evaluate_pair(engine, parent, final, scopes, confirm, holdout=True)["whole_task_eligible"]
    save(out / "result.json", {"status": "confirmed" if approved else "retain_parent",
         "selection": choice, "formal_performance_eligible": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        run(directory)
    finally:
        check_scan(directory)
