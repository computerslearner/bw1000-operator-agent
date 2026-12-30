"""Controlled long-axis development experiment. No formal campaign side effects."""
from dataclasses import replace
from pathlib import Path

from scripts.long_reduce_policy import OPTIONS
from scripts.qwen_fast_reduce import TASK, reduction_plan, vector
from scripts.run_qwen_families import assemble
from scripts.run_qwen_matrix import compare, evaluate_pair, shape_ids
from scripts.run_qwen_stability import MODEL, ROOT, SPEC, check_scan, digest, engine_for, read, require, save

PACKED = "854664a633f6dcfffd91b71c1ae2de6d7df9c0ff13d22c243d0f6aa31920d4d9"
BASE = "e34310e0671992add9e27ac80f7616fdbb03765a2f50c743a4a632e50cb1f7b9"
FAMILIES = ("wide_aligned", "tall_narrow")
TAIL = "irregular_row_tail"


def variant(rid, name):
    require(name in OPTIONS and rid in FAMILIES, "unexpected mechanism")
    v = vector(rid, 64)
    src = v.hip_source
    if name == "late":
        start = src.index("            float r = s - hi;")
        end = src.index("\n        }", start)
        src = src[:start] + "            if (dist <= 4) {\n" + src[start:end] + "\n            }" + src[end:]
    else:
        start = src.index("            u += a.x")
        end = src.index("\n        }", start)
        src = src[:start] + """            u += a.x; v += b.x; w += c.x; z += d.x;
            u1 += a.y; v1 += b.y; w1 += c.y; z1 += d.y;""" + src[end:]
        src = src.replace("    if (hlk_is_aligned16(p))", """    float u1=0.f, v1=0.f, w1=0.f, z1=0.f;
    if (hlk_is_aligned16(p))""").replace("float hi = (u + v) + (w + z);",
            "float hi = ((u + u1) + (v + v1)) + ((w + w1) + (z + z1));")
    old = f"qw_vec64_{rid}"
    symbol = f"axis_{name}_{rid}"
    require(src.count(old) == 1 and src != v.hip_source, "template drift")
    return replace(v, hip_source=src.replace(old, symbol),
                   launch_spec=replace(v.launch_spec, symbol=symbol))


def run(out):
    policy = out.parent / "policy"
    decision = read(policy / "choice.json")
    name = decision["choice"]
    require(name in OPTIONS and decision["model"] == MODEL and all(
        digest(policy / (k+".json")) == decision[k+"_sha256"] for k in ("request", "response")),
        "no verified selection")
    engine, rows = engine_for(TASK, out)
    wave, groups, options, splits = reduction_plan(engine, rows)
    vec = options["packed"]
    prior = assemble(wave, groups, {TAIL: vec[TAIL]}, rows, splits)
    packed = assemble(wave, groups, vec, rows, splits)
    require(engine.register_portfolio(prior) == BASE and engine.register_portfolio(packed) == PACKED,
            "development control drift")
    save(out/"plan.json", {"policy": decision, "control": PACKED, "prior": BASE,
         "driver": digest(Path(__file__)), "formal_performance_eligible": False,
         "families": shape_ids(groups), "order": [name, *[k for k in OPTIONS if k != name]]})
    locked = {}
    for mode in read(out/"plan.json")["order"]:
        folder = out/mode
        folder.mkdir()
        passed, gates = {}, {}
        for rid in FAMILIES:
            v = variant(rid, mode)
            gate = engine.validate_generated_c0(task_key=TASK, rows=groups[rid], variant=v,
                                                work_dir=folder/"validation"/rid)
            gates[rid] = {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                          "source": v.source_sha256, "diagnostic": gate.diagnostic[:350]}
            print(mode, rid, gates[rid]["stage"], flush=True)
            if gate.passed:
                passed[rid] = v
        save(folder/"gates.json", gates)
        if passed:
            candidate = assemble(packed, groups, passed, rows, splits)
            verdict = evaluate_pair(engine, packed, candidate,
                                    shape_ids({k: groups[k] for k in passed}), folder)
            if mode == name:
                locked = {k: v for k, v in passed.items() if verdict["regimes"][k]["recommend_history"]}
        check_scan(folder)
    selection = {k: name if k in locked else "packed" for k in groups if k != TAIL}
    save(out/"selection.json", selection)
    final = assemble(packed, groups, locked, rows, splits)
    confirm = out/"confirmation"
    confirm.mkdir()
    result = evaluate_pair(engine, prior, final, shape_ids({k: groups[k] for k in selection}),
                           confirm, holdout=True)
    save(out/"result.json", {"all_changed_confirmed": result["whole_task_eligible"],
                             "formal_performance_eligible": False})


if __name__ == "__main__":
    path = ROOT.parent/"runs"/"long"
    path.mkdir()
    try:
        run(path)
    finally:
        check_scan(path)
