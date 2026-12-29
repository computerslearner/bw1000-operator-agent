"""Diagnose L04 discrepancies. Only the unmodified, registered device reference decides PASS."""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

import numpy as np

from scripts.run_qwen_repair import TASK, SYMBOL, agent, input_case
from scripts.run_qwen_stability import check_scan, engine_for, require, save, digest


def wave(tree):
    """Lane zero of the archived Wave64 XOR butterfly, high bit first."""
    require(tree.dtype == np.float32 and tree.shape[-1] == 64, "expected 64 FP32 lanes")
    for width in (32, 16, 8, 4, 2, 1):
        tree = tree[..., :width] + tree[..., width:2 * width]
    return tree[..., 0]


def stages(x, compensated):
    rows = x.shape[0]
    columns = x.astype(np.float32).reshape(rows, -1, 256)
    local = np.zeros((rows, 256), dtype=np.float32)
    carry = np.zeros_like(local)
    for index in range(columns.shape[1]):
        val = columns[:, index, :]
        if compensated:
            val = val - carry
            carry = ((local + val) - local) - val
        local += val
    partial = wave(local.reshape(rows, 4, 64))
    block = wave(np.pad(partial, ((0, 0), (0, 60))))
    # Widen only for offline attribution of errors. Device arithmetic stays FP32.
    return {"local": local.sum(axis=1, dtype=np.float64),
            "wave": partial.sum(axis=1, dtype=np.float64), "block": block}


def diagnose(out):
    import torch
    case, _, sha = input_case()
    require(sha == "dce5f4c7024c2c9de89e29ba7bd370957f26513d536776a6c273ca705d210772",
            "only the pinned gd1 failure is covered by the simulation")
    engine, rows = engine_for(TASK, out)
    dims = next(r["values"] for r in rows if r["shape_id"] == "L04")
    require(dims == [2048, 8192], "shape drift")
    variant, source = agent.materialize_generated_c0(required_symbol=SYMBOL, response=case)
    launch = variant.launch_spec.resolve_for_dims(engine.abi.axes, dims, len(engine.abi.args))
    require(launch["grid"] == [dims[0], 1, 1] and launch["block"] == [256, 1, 1], "mapping drift")
    full = engine.abi.render_abi_preamble(dims, SYMBOL) + "\n" + source
    art = engine.compiler.compile_code_object(full, out / "compile", SYMBOL, emit_assembly=False)
    graph = {"binaries": [base64.b64encode(art.elf_bytes).decode()],
             "calls": [{"binary": 0, **{k: launch[k] for k in ("args", "symbol", "grid", "block", "shared")}}],
             "workspace": launch["workspace"]}
    io = [[dims, "float16"], [[dims[0], 1], "float32"]]
    agent.checked_graph(graph, len(io))
    lg = agent.LaunchGraph(graph, io)
    run, backend = agent.prepare_launch_or_fallback(lg)
    require(backend == "prepared", "native launcher required")
    x, = dict(engine._make_cases(dims))["uniform-s2027"]
    expected = engine.task.reference.reference(x)
    result = torch.full_like(expected, float("nan"))
    run(x, result)
    torch.cuda.synchronize()
    require(bool(torch.isfinite(result).all()), "nonfinite candidate")
    delta = (expected - result).abs()
    failed = (delta > engine.atol + engine.rtol * expected.abs()).cpu().numpy().ravel()
    device = result.cpu().numpy().ravel()
    ref = expected.cpu().numpy().ravel()
    inp = x.cpu().numpy()
    exact = inp.sum(axis=1, dtype=np.float64)
    normal, kahan = stages(inp, False), stages(inp, True)
    matches = bool(np.array_equal(kahan["block"], device))
    stats = {"device_bad_rows": int(failed.sum()), "source_sha256": variant.source_sha256,
             "max_error": float(delta.max()), "simulation_matches_device": matches,
             "row_count": len(device), "formal_performance_eligible": False,
             "script_sha256": digest(Path(__file__)),
             "different_rows_plain_vs_kahan": int((normal["block"] != kahan["block"]).sum())}
    if matches and failed.any():
        # Sum of 8192 finite binary16 values in [-1,1] fits exactly in binary64.
        error = {k: (v.astype(np.float64) - exact)[failed] for k, v in
                 {**kahan, "reference": ref}.items()}
        stats["failed_row_max_abs_error_vs_exact"] = {k: float(np.abs(v).max()) for k, v in error.items()}
        stats["opposite_rounding_rows"] = int((error["block"] * error["reference"] < 0).sum())
        stats["correctly_rounded_fp32_bad_rows"] = int(
            (np.abs(exact.astype(np.float32) - ref) > engine.atol + engine.rtol * np.abs(ref)).sum())
    save(out / "result.json", stats)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        diagnose(args.out)
    finally:
        check_scan(args.out)
