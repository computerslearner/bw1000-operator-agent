"""Qwen-only development pilot for evidence-driven row reduction."""
from pathlib import Path
from statistics import geometric_mean

from agent.hip_skeleton_agent import OpenAICompatTransport
from optimization.hip_multishape import HIPRegimeVariant, initialize_portfolio_from_generated_hip
from optimization.hip_row_reduction import DOMAINS, make_row_sum, row_sum_description, validate_row_sum
from optimization.shape_registry import load_shape_spec, task_shapes
from scripts.confirm_qwen_stability import HOLDOUT, measure
from scripts.run_qwen_stability import MODEL, ROOT, SPEC, URL, check_scan, digest, engine_for, read, require, save

TASK = "reduce_sum_v1"
TRANSFER = "configs/hip_generalization_development_check_v1.json"
STAGES = ("memory_access", "parallelism", "accumulation", "synchronization", "stop")
JUDGE = {"type": "object", "properties": {"mechanism": {"type": "string", "enum": list(STAGES)},
         "hypothesis": {"type": "string"}}, "required": ["mechanism", "hypothesis"],
         "additionalProperties": False}
CODE = {"type": "object", "properties": {
    key: {"type": "boolean" if type(domain[0]) is bool else "integer", "enum": list(domain)}
    for key, domain in DOMAINS.items()}, "required": list(DOMAINS), "additionalProperties": False}


def geometry(rows, measured):
    result = []
    for row in sorted(rows, key=lambda row: tuple(row["values"])):
        m, n = row["values"]
        timing = measured["shapes"][row["shape_id"]]
        result.append({"rows": m, "columns": n, "input_bytes": m * n * 2,
                       "row_bytes_mod_16": (n * 2) % 16,
                       "complete_call_us": timing["candidate_us"],
                       "reference_us": timing["pytorch_us"]})
    return result


def submit(transport, role, prompt, payload, schema, out):
    out.mkdir()
    response = transport.invoke(role=role, system_prompt=prompt, user_payload=payload,
                                schema=schema, receipt_dir=out, max_tokens=1024)
    state = read(out/"request-state.json")
    require(state["status"] == "complete" and state["finish_reason"] == "stop" and state["model"] == MODEL
            and read(out/"response.json")["model"] == MODEL
            and state["request_sha256"] == digest(out/"request.json")
            and state["response_sha256"] == digest(out/"response.json"), "unexpected model receipt")
    check_scan(out)
    return response.parsed


def portfolio(engine, kernel):
    variant = HIPRegimeVariant("__default__", kernel.hip_source, kernel.launch_spec, kernel.primitive_id)
    return initialize_portfolio_from_generated_hip(TASK, engine.abi, variant, shape_spec=SPEC), variant


def candidate(engine, rows, params, directory):
    try:
        validate_row_sum(params)
    except ValueError as exc:
        return None, {"stage": "parameter_validation", "passed": False, "reason": str(exc)}
    p, v = portfolio(engine, make_row_sum("generated_row_sum", params))
    gate = engine.validate_generated_c0(task_key=TASK, rows=rows, variant=v, work_dir=directory/"gate")
    fields = ("vgpr_count", "sgpr_count", "scratch_spill_bytes", "vgpr_spill_count", "lds_bytes")
    resources = {k: (gate.isa or {}).get(k) for k in fields}
    result = {"stage": gate.failed_stage or "verified", "passed": gate.passed,
              "resources": resources, "reason": gate.diagnostic[:400]}
    return (p if gate.passed else None), result


def failure_feedback(checks, rows):
    import re

    result = {k: checks.get(k) for k in ("stage", "resources")}
    text = checks.get("reason", "")
    if checks["stage"] == "parameter_validation":
        result["constraint"] = text
    if checks["stage"] == "gate0_preflight":
        result["codes"] = re.findall(r'"code": "([A-Z_0-9]+)"', text)
    if checks["stage"] == "gate2_correctness":
        for row in rows:
            if text.startswith(row["shape_id"] + "/"):
                result["geometry"] = row["values"]
                break
        match = re.search(r"bad=(\d+) max_err=([0-9.eE+-]+)", text)
        if match:
            result["bad_values"], result["max_abs_error"] = int(match[1]), float(match[2])
    return result


def run(out):
    engine, rows = engine_for(TASK, out)
    transport = OpenAICompatTransport(base_url=URL, model=MODEL, temperature=0, seed=4361,
                                      max_retries=0, timeout_s=180)
    from optimization.hip_gfx936_library import make_reduce_sum_hip

    reference_kernel = make_reduce_sum_hip(symbol="portable_reference", threads_per_row=64,
                                            vec_width=1, accum_mode="kahan_f32")
    reference, _ = portfolio(engine, reference_kernel)
    parent = measure(engine, reference, SPEC, out/"reference")
    save(out/"reference.json", parent)
    state = {"observations": geometry(rows, parent), "hardware": "BW1000 gfx936, Wave64",
             "primitive": row_sum_description(), "reference_parameters": reference_kernel.knobs,
             "metric": "wall-group complete-call median", "hardware_counters": None}
    decision = submit(transport, "judge", "Diagnose a measurable bottleneck. Select one mechanism "
                      "and provide one falsifiable hypothesis. Return JSON.", state, JUDGE, out/"judge")
    require(set(decision) == {"mechanism", "hypothesis"} and decision["mechanism"] in STAGES, "invalid diagnosis")
    if decision["mechanism"] == "stop":
        save(out/"result.json", {"status": "judge_stopped", "formal_performance_eligible": False})
        return
    proposal_context = {**state, "diagnosis": decision}
    params = submit(transport, "coder", "Propose one legal parameter set. Favor a testable change "
                    "based on the observations and preserve the numerical contract.", proposal_context, CODE, out/"coder")
    attempted = []
    selected = None
    for index in range(2):
        directory = out/f"attempt-{index+1}"
        directory.mkdir()
        selected, checks = candidate(engine, rows, params, directory)
        if checks["passed"]:
            checks.pop("reason", None)
        save(directory/"validation.json", checks)
        attempted.append(checks)
        if checks["passed"] or index == 1:
            break
        # Raw paths, shape labels and compiler dumps stay in the receipt.
        feedback = failure_feedback(checks, rows)
        params = submit(transport, "debugger", "Repair this failed parameter set using the error stage "
                        "and observations. Submit one legal parameter set.", {**proposal_context,
                        "failed_parameters": params, "validation": feedback}, CODE, out/"debugger")
    if selected is None:
        save(out/"result.json", {"status": "validation_failed", "attempts": attempted,
                                 "formal_performance_eligible": False})
        return
    observed = measure(engine, selected, SPEC, out/"candidate")
    save(out/"candidate.json", observed)
    save(out/"candidate-lock.json", {"developer_id": observed["id"], "parameters": params,
         "kernel_sha256": next(iter(selected.variants.values())).source_sha256,
         "validation_split_sha256": digest(ROOT/TRANSFER)})
    # This split is a development experiment and is excluded from formal blind validation.
    development_shapes = {tuple(r["values"]) for spec in (SPEC, HOLDOUT)
                          for r in task_shapes(TASK, spec=load_shape_spec(ROOT/spec))}
    transfer = task_shapes(TASK, spec=load_shape_spec(ROOT/TRANSFER))
    require(not development_shapes.intersection(tuple(r["values"]) for r in transfer), "transfer overlap")
    for arm, package in (("reference", reference), ("candidate", selected)):
        try:
            measure(engine, package, TRANSFER, out/f"transfer-{arm}")
        except ValueError as exc:
            if str(exc) != "full evaluation failed":
                raise
    finalize_transfer(out)


def finalize_transfer(out):
    from agent.hip_skeleton_agent import _extract_timing_metrics
    from scripts.run_qwen_stability import PCI

    lock = read(out/"candidate-lock.json")
    candidate = read(out/"candidate.json")
    require(candidate["id"] == lock["developer_id"] and
            lock["validation_split_sha256"] == digest(ROOT/TRANSFER), "candidate lock drift")
    result = {}
    for arm in ("reference", "candidate"):
        receipt = read(out/f"transfer-{arm}"/"eval_receipt.json")
        report_path = Path(receipt["report_path"]).resolve()
        require(report_path.is_relative_to(ROOT/"reports/evaluations")
                and receipt["report_sha256"] == digest(report_path), "unbound transfer receipt")
        report = read(report_path)
        require(receipt["candidate_id"] == report["source_candidate_id"]
                and report["device"]["pci_bus_id"] == PCI
                and receipt["status"] == report["status"], "inconsistent transfer report")
        row = {"status": report["status"], "report_sha256": receipt["report_sha256"]}
        if report["status"] == "provisional_pass":
            row["vs_pytorch"] = {k: r["vs_pytorch_speedup"] for k, r in _extract_timing_metrics(report).items()}
        elif report["status"] == "numeric_fail":
            fields = ("shape_id", "values", "pattern", "max_abs_error", "bad_element_count",
                      "reference_at_worst", "candidate_at_worst")
            row["failures"] = [{k: case[k] for k in fields} for case in report["correctness"]["cases"]
                               if case["status"] == "numeric_fail"]
        result[arm] = row
    attempts = [read(p) for p in sorted(out.glob("attempt-*/validation.json"))]
    save(out/"result.json", {"status": "development_measured" if all(
        r["status"] == "provisional_pass" for r in result.values()) else "transfer_rejected",
        "attempts": attempts, "transfer": result,
        "main_vs_pytorch_geomean": geometric_mean(r["vs_pytorch"] for r in candidate["shapes"].values()),
        "formal_performance_eligible": False})


if __name__ == "__main__":
    import argparse
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    name = args.run_name
    require(re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name), "invalid run directory name")
    out = ROOT.parent/"runs"/name
    try:
        if args.finalize:
            finalize_transfer(out)
        else:
            out.mkdir()
            run(out)
    finally:
        check_scan(out)
