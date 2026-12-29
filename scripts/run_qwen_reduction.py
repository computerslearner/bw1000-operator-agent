"""Qwen-only repair selection for recurrent ReduceSum Gate 2 failures.

No raw text from the strategy request enters the compiler. The engineering
pair is evaluated even when the policy abstains or the model is unavailable.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from agent import hip_skeleton_agent as agent
from optimization.hip_multishape import initialize_portfolio_from_generated_hip, partition_task_shapes
from scripts.check_qwen_reduce_control import patch
from scripts.confirm_qwen_stability import HOLDOUT, measure
from scripts.run_qwen_matrix import PREVIOUS, compare, shape_ids
from scripts.run_qwen_repair import SYMBOL, TASK, input_case, input_guard, recurring
from scripts.run_qwen_stability import (
    MODEL, SPEC, URL, check_scan, digest, engine_for, read, require, save,
)

CHOICES = ("shared_tree", "wave_pair")
SCHEMA = {"type": "object", "properties": {
    "choice": {"type": "string", "enum": [*CHOICES, "abstain"]}},
    "required": ["choice"], "additionalProperties": False}
SYSTEM = ("You select an FP32 reduction repair on BW1000 gfx936. For repeated numerical "
          "failures prefer accuracy first and then lower synchronization cost. Select "
          "one listed choice, or abstain if unsupported. Return JSON only, no code.")
EVIDENCE = {
    "runs/repair/reduce_sum_v1/baseline.json": "f619d73ebd22f672b71617c098b27da32bcb258178c08a6064cab65d7b44133c",
    "runs/attribution/reduce_sum_v1/result.json": "4853fd8211ca75b14f78c3e7f41b77a75a9c787034f2f2366b7f9a4e0b7dd50a",
    "control/reduce_sum_v1/result.json": "4eb26517ba293498653915e72ff3402d55a1329c69a3a110ed5ba544884a087d",
}

WAVE = """
    // Pairwise TwoSum in each Wave64. Carry the Kahan correction with its sign.
    extern __shared__ float scratch[];
    float hi = local_sum, lo = -local_comp;
    const int wave = tid >> 6, lane = tid & 63;
    #pragma unroll
    for (int dist = 32; dist; dist >>= 1) {
        float b = __shfl_xor(hi, dist, 64);
        float tail = __shfl_xor(lo, dist, 64);
        float s = hi + b;
        float z = s - hi;
        float e = (hi - (s - z)) + (b - z);
        lo = (lo + tail) + e;
        hi = s;
    }
    if (lane == 0) {
        scratch[wave] = hi;
        scratch[4 + wave] = lo;
    }
    __syncthreads();
    if (wave == 0) {
        hi = lane < 4 ? scratch[lane] : 0.0f;
        lo = lane < 4 ? scratch[4 + lane] : 0.0f;
        #pragma unroll
        for (int dist = 2; dist; dist >>= 1) {
            float b = __shfl_xor(hi, dist, 64);
            float tail = __shfl_xor(lo, dist, 64);
            float s = hi + b;
            float z = s - hi;
            float e = (hi - (s - z)) + (b - z);
            lo = (lo + tail) + e;
            hi = s;
        }
        if (lane == 0) output[row] = hi + lo;
    }
}
"""


def repair_proposals(source, attempts, replay, diagnostic, control, origin):
    require(recurring(attempts) and replay["expected"] == attempts[-1]["diagnostic"]
            and replay["replay"]["stage"] == "gate2_correctness"
            and replay["replay"]["diagnostic"] == replay["expected"], "different failure")
    require(replay["archived_response_sha256"] == control["origin"] == origin, "origin drift")
    original, _ = agent.materialize_generated_c0(required_symbol=SYMBOL, response=source)
    require(original.source_sha256 == replay["replay"]["source_sha256"] == diagnostic["source_sha256"]
            and original.launch_spec.to_dict() == replay["replay"]["launch"]
            and original.launch_spec.block == (256, 1, 1), "source or launch drift")
    errors = diagnostic["failed_row_max_abs_error_vs_exact"]
    require(diagnostic["simulation_matches_device"] and diagnostic["device_bad_rows"] > 0
            and errors["local"] == 0 and errors["wave"] > 0, "failure not attributed to wave")
    shared = patch(source)
    wave = {**source, "shared_bytes_expr": "8 * 4",
            "hip_source": source["hip_source"].split("// Shared memory for block reduction")[0].rstrip()
                          + "\n" + WAVE}
    variants = {k: agent.materialize_generated_c0(required_symbol=SYMBOL, response=v)[0]
                for k, v in zip(CHOICES, (shared, wave))}
    require(control["result"]["passed"] and
            control["result"]["source_sha256"] == variants["shared_tree"].source_sha256,
            "control drift")
    return variants


def parse_choice(response):
    require(isinstance(response, dict) and set(response) == {"choice"}
            and response["choice"] in (*CHOICES, "abstain"), "unsupported policy response")
    return response["choice"]


def select_strategy(out, errors):
    require(not agent.validate_xgrammar_schema(SCHEMA), "invalid strategy schema")
    transport = agent.OpenAICompatTransport(base_url=URL, model=MODEL, seed=4211, temperature=0,
                                           max_retries=0, timeout_s=180)
    payload = {
        "task": TASK, "failure": "repeated gate2_correctness after local Kahan",
        "observed_absolute_error": errors,
        "contract": "binary16 input, FP32 accumulation/output, one block of 256 threads per row",
        "shared_tree": "LDS TwoSum tree, 2048 bytes, 9 barriers, verified on development inputs",
        "wave_pair": "Wave64 TwoSum with 4 compensated partial sums, 32 bytes, 1 barrier, must validate",
    }
    started = time.monotonic()
    try:
        answer = transport.invoke(role="repair_policy", system_prompt=SYSTEM, user_payload=payload,
                                  schema=SCHEMA, receipt_dir=out, max_tokens=1024)
        choice = parse_choice(answer.parsed)
        status = "abstained" if choice == "abstain" else "selected"
    except (ValueError, TypeError, KeyError, IndexError):
        choice, status = None, "invalid_response"
    except RuntimeError as exc:
        if "LLM request failed" not in str(exc):
            raise
        choice, status = None, "timeout" if "timed out" in str(exc) else "transport_error"
    state = read(out / "request-state.json")
    require(state["request_sha256"] == digest(out / "request.json")
            and state["model"] == MODEL and state["base_url"] == URL, "wrong policy transport")
    if state.get("response_sha256"):
        require(state["response_sha256"] == digest(out / "response.json"), "response drift")
    if choice is not None and not (
            state["status"] == "complete" and state["finish_reason"] == "stop"
            and read(out / "response.json").get("model") == MODEL):
        status, choice = "invalid_response", None
    return {"status": status, "choice": choice, "requests": 1, "model": MODEL,
            "elapsed_seconds": round(time.monotonic() - started, 2),
            **{k: state.get(k) for k in ("request_sha256", "response_sha256",
                                         "prompt_tokens", "completion_tokens")}}


def run(out):
    source, attempts, origin = input_case()
    for rel, expected in EVIDENCE.items():
        require(digest(PREVIOUS.parent / rel) == expected, "attribution drift")
    replay, diagnosis, control = [read(PREVIOUS.parent / rel) for rel in EVIDENCE]
    variants = repair_proposals(source, attempts, replay, diagnosis, control, origin)
    save(out / "plan.json", {"task": TASK, "evidence": EVIDENCE, "origin": origin,
         "driver_sha256": digest(Path(__file__)), "formal_performance_eligible": False,
         "variants": {name: {"source": v.source_sha256, "launch": v.launch_spec.to_dict()}
                      for name, v in variants.items()}})
    policy = select_strategy(out / "model", diagnosis["failed_row_max_abs_error_vs_exact"])
    save(out / "policy.json", policy)
    check_scan(out / "model")
    print("policy", policy["status"], policy["choice"], flush=True)
    engine, rows = engine_for(TASK, out)
    portfolios, outcomes, main = {}, {}, {}
    # Validate the selected variant first, without revising the model decision.
    for name in sorted(CHOICES, key=lambda x: x != policy["choice"]):
        v = variants[name]
        require(not input_guard(v, rows, engine.abi), "outside FP32 repair scope")
        gate = engine.validate_generated_c0(task_key=TASK, rows=rows, variant=v,
                                            work_dir=out / name / "validation")
        outcomes[name] = {"passed": gate.passed, "stage": gate.failed_stage or "verified",
                          "source": v.source_sha256, "diagnostic": gate.diagnostic[:400]}
        save(out / name / "gate.json", outcomes[name])
        print(name, outcomes[name]["stage"], flush=True)
        if gate.passed:
            p = initialize_portfolio_from_generated_hip(TASK, engine.abi, v, shape_spec=SPEC)
            portfolios[name] = p
            main[name] = measure(engine, p, SPEC, out / name / "full")
    save(out / "main.json", main)
    groups = shape_ids(partition_task_shapes(TASK, rows))
    approved = False
    if len(main) == 2:
        verdict = compare(engine, out, main["shared_tree"]["id"], main["wave_pair"]["id"], groups)
        approved = verdict["whole_task_eligible"]
    # Descriptive holdout only. Lock the decision before observing it.
    choice = policy["choice"]
    save(out / "decision.json", {"whole_wave_eligible": approved, "model_choice": choice,
         "model_choice_validated": outcomes[choice]["passed"] if choice in outcomes else None,
         "groups": groups, "formal_performance_eligible": False})
    hold = {k: measure(engine, p, HOLDOUT, out / k / "holdout") for k, p in portfolios.items()}
    save(out / "holdout.json", hold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    directory = parser.parse_args().out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        run(directory)
    finally:
        check_scan(directory)
