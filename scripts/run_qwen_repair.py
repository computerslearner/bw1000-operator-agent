"""Controlled single-step repair of the archived Qwen ReduceSum numeric failure."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from agent import hip_skeleton_agent as agent
from scripts.run_qwen_stability import (
    FINAL, MODEL, URL, check_scan, digest, engine_for, read, require, save, verify_origin,
)

TASK = "reduce_sum_v1"
SYMBOL = TASK + "_c0_hip"
TRIALS = (3101, 3102, 3103)
SOURCE = FINAL / "runs/qwen38_prior" / TASK / "seed2027-a2"
GUIDANCE = (
    "The same failing shape and error recurred after thread-local Kahan. Do not repeat just "
    "that change. Change the reduction order across lanes AND waves. One option is to merge "
    "FP32 (sum, residual) pairs using error-free TwoSum in a balanced tree, propagate residuals "
    "through LDS and round only once at output. Keep uniform barriers; handle tail inputs. "
    "No sizeof or C expressions in launch fields. Use one block per row, grid=(HIP_DIM_M,1,1)."
)


def recurring(attempts):
    """Require the same concrete discrepancy, not just the same gate number."""
    if len(attempts) < 2:
        return False
    x, y = attempts[-2:]
    return (x["failed_stage"] == y["failed_stage"] == "gate2_correctness"
            and x["diagnostic"] == y["diagnostic"]
            and bool(re.search(r": bad=[1-9]\d* max_err=", x["diagnostic"])))


def input_case():
    traj = verify_origin(SOURCE, TASK)
    require(read(SOURCE / "audit.json")["verdict"] == "GENERATION_FAILED", "wrong source verdict")
    attempts = traj["generation"]["attempts"][:2]
    require(recurring(attempts) and attempts[-1]["tag"] == "gd1", "not a repeated failure")
    rec = SOURCE / "round-0/gen-debugger-1"
    state = read(rec / "request-state.json")
    require(state["model"] == MODEL and state["status"] == "complete", "wrong response origin")
    require(digest(rec / "response.json") == state["response_sha256"], "response drift")
    generated = json.loads(read(rec / "response.json")["choices"][0]["message"]["content"])
    # Original grid.y=N duplicated the row writer. Replay identical HIP bytes with grid.y=1.
    require(generated["grid_y_expr"] == "ceildiv(N, 1)" and
            not re.search(r"blockIdx\s*\.\s*y", generated["hip_source"]), "unexpected historical mapping")
    return {**generated, "grid_y_expr": "1"}, attempts, state["response_sha256"]


def trial_order():
    for i, seed in enumerate(TRIALS):
        arms = ("standard", "mechanism")
        for arm in (arms[::-1] if i % 2 else arms):
            yield seed, arm


def payload(abi, rows, source, attempts, arm):
    require(arm in ("standard", "mechanism"), "unknown arm")
    item = agent.build_gen_coder_payload(task_key=TASK, required_symbol=SYMBOL, abi=abi, shapes=rows)
    item.update(failed_stage=attempts[-1]["failed_stage"], failure_diagnostic=attempts[-1]["diagnostic"],
                failing_hip_source=source[:4200],
                comparison_contract="Use FP32 accumulation and output, no FP64. One block per row, "
                                    "1D grid and block. The same contract applies to both arms.")
    if arm == "mechanism" and recurring(attempts):
        item["repair_hint"] = GUIDANCE
    return item


def input_guard(variant, rows, abi):
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", variant.hip_source, flags=re.S)
    if re.search(r"\b(double|float64_t|__fp64|double[234])\b", code):
        return "outside FP32 repair contract"
    if variant.launch_spec.symbol != SYMBOL:
        return "changed entry point"
    for row in rows:
        plan = variant.launch_spec.resolve_for_dims(abi.axes, row["values"], len(abi.args))
        if list(plan["grid"]) != [row["values"][0], 1, 1] or list(plan["block"][1:]) != [1, 1]:
            return "requires one 1D block per row"
    return ""


def validate(engine, rows, response, out):
    try:
        variant, _ = agent.materialize_generated_c0(required_symbol=SYMBOL, response=response)
        guard = input_guard(variant, rows, engine.abi)
    except (ValueError, TypeError, KeyError, SyntaxError, ZeroDivisionError):
        return {"passed": False, "stage": "launch_invalid"}
    if guard:
        return {"passed": False, "stage": "protocol", "diagnostic": guard}
    result = engine.validate_generated_c0(task_key=TASK, rows=rows, variant=variant, work_dir=out)
    return {"passed": result.passed, "stage": result.failed_stage or "verified",
            "diagnostic": result.diagnostic[:400], "source_sha256": variant.source_sha256,
            "launch": variant.launch_spec.to_dict()}


def experiment(out):
    source, attempts, response_hash = input_case()
    engine, rows = engine_for(TASK, out)
    original = validate(engine, rows, source, out / "baseline")
    save(out / "baseline.json", {"replay": original, "archived_response_sha256": response_hash,
         "archived_trajectory_sha256": digest(SOURCE / "trajectory.json"),
         "grid_y_change": ["ceildiv(N, 1)", "1"], "expected": attempts[-1]["diagnostic"]})
    check_scan(out)
    require(original["stage"] == "gate2_correctness" and original["diagnostic"] == attempts[-1]["diagnostic"],
            "failed to reproduce the archived diagnostic; stopping before Qwen")
    print("baseline reproduced", flush=True)
    records = []
    for seed, arm in trial_order():
        folder = out / f"seed{seed}" / arm
        folder.mkdir(parents=True, exist_ok=False)
        data = payload(engine.abi, rows, source["hip_source"], attempts, arm)
        transport = agent.OpenAICompatTransport(base_url=URL, model=MODEL, seed=seed, temperature=.2,
                                               timeout_s=900, max_retries=0)
        print("start", seed, arm, flush=True)
        try:
            answer = transport.invoke(role="gen_debugger", system_prompt=agent.SYSTEM_GEN_DEBUGGER,
                                      user_payload=data, schema=agent.GEN_DEBUGGER_SCHEMA,
                                      receipt_dir=folder, max_tokens=12288)
        except ValueError as exc:
            if "model_output_truncated" not in str(exc) and not isinstance(exc, json.JSONDecodeError):
                raise
            outcome = {"passed": False, "stage": "invalid_response"}
        else:
            outcome = validate(engine, rows, answer.parsed, folder / "validation")
        state = read(folder / "request-state.json")
        result = {"arm": arm, "seed": seed, **outcome,
                  **{key: state[key] for key in ("request_sha256", "response_sha256",
                                                 "prompt_tokens", "completion_tokens", "elapsed_s")}}
        save(folder / "outcome.json", result)
        check_scan(folder)
        records.append(result)
        print("end", seed, arm, result["stage"], flush=True)
    save(out / "result.json", {"task": TASK, "formal_performance_eligible": False,
         "model": MODEL, "driver_sha256": digest(Path(__file__)), "trials": records})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(TASK,))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    try:
        experiment(out)
    finally:
        check_scan(out)


if __name__ == "__main__":
    main()
