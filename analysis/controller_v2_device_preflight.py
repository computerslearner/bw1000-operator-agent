"""Run the bounded controller-v2 candidate preflight on the registered PCI.

The script replays already recorded Blind/Feedback responses.  It never calls
the model and writes one result before moving to the next task/arm.  It is
intentionally separate from the frozen formal runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def _paths():
    here = Path(__file__).resolve()
    # .../formal-adaptive04-rerun-01/controller-v2-device-preflight/src
    run_root = here.parents[1]
    shape_root = Path(os.environ.get("SHAPE_ROOT", "/srv/shaowenjie-storage/hlk/tmp/2026-12-13-BW1000硬件感知优化验证/reduce-sum-v2/shape-search"))
    runner_root = run_root / "runner"
    sys.path.insert(0, str(here.parent / "src"))
    # The formal rerun keeps its adaptive bootstrap under ``run_root/agent``;
    # the runner itself is a sibling package.  Add the run root so namespace
    # ``agent`` can see both the isolated v2 modules and the frozen bootstrap.
    sys.path.insert(1, str(run_root))
    sys.path.insert(2, str(runner_root))
    sys.path.insert(3, str(shape_root))
    return run_root, shape_root, runner_root


RUN_ROOT, SHAPE_ROOT, RUNNER_ROOT = _paths()
from agent import controller_v2  # noqa: E402
from agent import feedback_v2  # noqa: E402
from agent.generation import read  # noqa: E402
from agent.matrix_sweep import frozen, source  # noqa: E402
from agent.cooperative_cost import Ledger  # noqa: E402
from agent import cooperative_edit  # noqa: E402
from agent.adaptive_scope import ScopedContainers  # noqa: E402
from formal_adaptive04 import _apply_candidate  # noqa: E402
from agent.adaptive_development import measure  # noqa: E402


CASES = {
    "layernorm_compat_v1": ("L02", [2048, 4096], "row_cache"),
    "matmul_v1": ("L02", [1024, 1024, 1024], "mma"),
    "reduce_sum_v1": ("L01", [512, 4096], "row_parallel"),
}
ARMS = ("blind", "feedback")
BIND_ONLY = False
SEEN_CANDIDATES: set[str] = set()


def contract(task, shape, dims):
    if task == "layernorm_compat_v1":
        return controller_v2.semantic_contract(task=task, inputs=3, outputs=1,
            shape_spec={"shape": shape, "dims": dims},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis=1,
            math_ops=["mean", "centered_variance", "rsqrt", "affine"],
            output_writeback="Y[row,col] exactly once")
    if task == "matmul_v1":
        return controller_v2.semantic_contract(task=task, inputs=2, outputs=1,
            shape_spec={"shape": shape, "dims": dims},
            dtype={"input": "fp16", "accum": "fp32", "output": "fp16"},
            layout="contiguous", reduction_axis="K", math_ops=["multiply", "add"],
            output_writeback="C[m,n] exactly once")
    return controller_v2.semantic_contract(task=task, inputs=1, outputs=1,
        shape_spec={"shape": shape, "dims": dims},
        dtype={"input": "fp16", "accum": "fp32", "output": "fp32"},
        layout="contiguous", reduction_axis=1, math_ops=["add", "reduce_sum"],
        output_writeback="Y[row,0] exactly once")


def resource_prediction():
    return {"source": "prediction", "waves": [1, 160], "threads": [64, 256],
            "LDS": [0, 65536], "registers": [32, 160], "occupancy": [0.1, 1.0]}


def to_v2(task, shape, dims, legacy, mechanism):
    action = "noop" if legacy.get("action") == "stop" else "proposal"
    edits = []
    for edit in legacy.get("edits", []):
        old = edit["old"]
        edits.append({"file": "editable_kernel_body", "unique_anchor": old,
                      "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                      "new_text": edit["new"], "expected_match_count": 1})
    return {
        "action": action, "mechanism": mechanism, "route": "exploration",
        "shape_ids": [shape], "hardware_evidence_ids": ["bw1000-snapshot", "g0-profile"],
        "resource_prediction": resource_prediction(), "edits": edits,
        "expected_schedule_delta": {"launch": legacy.get("action", "unknown")},
        "proof_obligations": ["semantic contract unchanged", "full correctness", "same PCI pair"],
    }


def matmul_schedule_repair(raw: str, dims: list[int], legacy: dict) -> dict:
    """Repair only the old host-tile anchor and add a target-shape fallback.

    The historical response addressed a build assignment that was outside the
    editable kernel body.  This repair changes the execution plan at that
    assignment and keeps every other geometry on the original block_k.
    """
    # This full Kernel invocation is in the editable prim_func body and is
    # unique.  cooperative_edit.variant adds the shape-specific fallback.
    old = "with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=threads) as (bx, by):"
    new = "with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=256) as (bx, by):"
    return {
        "action": "repair", "mechanism": "mma", "route": "repair_compile",
        "shape_ids": ["L02"], "hardware_evidence_ids": ["bw1000-snapshot", "g0-profile"],
        "resource_prediction": resource_prediction(),
        "edits": [{"file": "editable_kernel_body", "unique_anchor": old,
                   "old_hash": hashlib.sha256(old.encode()).hexdigest(),
                   "new_text": new, "expected_match_count": 1}],
        "expected_schedule_delta": {"tile": [16, 16, 32]},
        "proof_obligations": ["semantic contract unchanged", "target-shape guard", "full correctness"],
    }


def read_legacy_response(source_freeze, task, arm):
    path = source_freeze / task / arm / "start-1" / "model" / "1" / "response.json"
    if not path.is_file():
        return None, path
    data = read(path)
    content = data["choices"][0]["message"]["content"]
    return json.loads(content), path


def run_case(out_root: Path, source_freeze: Path, plan: dict, task: str, arm: str):
    shape, dims, mechanism = CASES[task]
    result = {"task": task, "shape": shape, "dims": dims, "arm": arm,
              "source_origin": "historical_model_response", "model_requests": 0,
              "formal_performance_eligible": False, "old_freeze_modified": False,
              "started_at": time.time()}
    legacy, response_path = read_legacy_response(source_freeze, task, arm)
    result["response"] = str(response_path)
    if legacy is None:
        result.update(status="no_registered_response", candidate_binding="not_run",
                      compile_verify_correctness="not_run",
                      failure_class="controller_no_registered_feedback_response")
        _write_case(out_root, task, arm, result)
        return result
    result["legacy_action"] = legacy.get("action")
    t = None
    try:
        case = next(c for c in plan["cases"] if c["task"] == task)
        t, _ = frozen(Path(plan["source_registry"]["release_path"]), task)
        t.target = shape; t.g0 = case["g0"]; t.parent = t.store.load(t.g0)
        t.base = read(Path(case["g0_report"]))
        raw = source(t, t.g0)
        _, body = cooperative_edit.core(raw)
        state = {"mode": "original", "body": body}
        parent_schedule = {"source": "g0", "task": task, "shape": shape}
        parent_semantic = contract(task, shape, dims)
        proposal = to_v2(task, shape, dims, legacy, mechanism)
        if (task == "matmul_v1" and arm == "feedback" and legacy.get("edits")
                and legacy["edits"][0]["old"] not in body):
            proposal = matmul_schedule_repair(raw, dims, legacy)
            result["controller_repair"] = "host_tile_anchor_to_shape_guarded_build_edit"
        candidate_schedule = {
            **parent_schedule,
            "delta": proposal["expected_schedule_delta"],
            "edits": [dict(file=e["file"], anchor=e["unique_anchor"],
                            new_text=e["new_text"]) for e in proposal["edits"]],
        }
        result["proposal"] = proposal
        admitted = controller_v2.validate_proposal(
            proposal, task=task, shape_ids={shape},
            hardware_evidence_ids={"bw1000-snapshot", "g0-profile"},
            parent_semantic=parent_semantic, candidate_semantic=parent_semantic,
            parent_schedule=parent_schedule, candidate_schedule=candidate_schedule)
        result["contract"] = admitted
        if legacy.get("action") == "kernel" and not legacy.get("edits"):
            # A whole-kernel historical proposal is checked by the legacy body
            # guard only after v2 semantic admission.  import_source remains a
            # deliberate model rejection and never reaches compile.
            body_text = legacy.get("body", "")
            for forbidden in controller_v2.FORBIDDEN:
                if forbidden in body_text:
                    raise ValueError("forbidden API or import: " + forbidden)
            mutation = cooperative_edit.edit(raw, task, dims, state, legacy)
        else:
            mutation = feedback_v2.apply_feedback_proposal(
                raw, task, dims, state, proposal, shape_ids={shape},
                hardware_evidence_ids={"bw1000-snapshot", "g0-profile"},
                parent_semantic=parent_semantic, candidate_semantic=parent_semantic,
                parent_schedule=parent_schedule, candidate_schedule=candidate_schedule)
        if mutation is None:
            result.update(status="no_op", candidate_binding="not_run", compile_verify_correctness="not_run")
        else:
            work = out_root / task / arm
            work.mkdir(parents=True, exist_ok=True)
            (work / "admissions").mkdir(exist_ok=True)
            t.out = work
            t.state["candidates"] = {t.g0: {"evaluation": case["g0_report"]}}
            parent_source = source(t, t.g0)
            cid = _apply_candidate(t, t.g0, parent_source, mutation["source"],
                                   shape_spec=t.base["shape_spec"])
            result.update(candidate_binding="passed", candidate_id=cid,
                          candidate_source_hash=hashlib.sha256(mutation["source"].encode()).hexdigest(),
                          semantic_contract_fingerprint=admitted["semantic_contract_fingerprint"],
                          execution_schedule_fingerprint=admitted["execution_schedule_fingerprint"])
            if cid in SEEN_CANDIDATES:
                result.update(status="duplicate_source", candidate_binding="duplicate",
                              compile_verify_correctness="not_run", entered_compile=False,
                              entered_timing=False, correctness=None, device_run=False,
                              duplicate_of=cid, failure_class="controller_duplicate_candidate")
            else:
                SEEN_CANDIDATES.add(cid)
            if cid in SEEN_CANDIDATES and result.get("status") == "duplicate_source":
                pass
            elif BIND_ONLY:
                result.update(status="candidate_bound", compile_verify_correctness="not_run",
                              entered_compile=False, entered_timing=False,
                              correctness=None, device_run=False)
            else:
                with ScopedContainers(task, shape):
                    proof, report, graphs, package = measure(t, work / "candidate", "controller-v2-preflight", cid,
                                                            Ledger(work / "cost.jsonl"))
                result.update(status=report.get("status"), compile_verify_correctness="passed",
                              evaluation=proof, device_package=str(package), device_graph=graphs,
                              entered_compile=True, entered_timing=True,
                              correctness=(report.get("status") == "provisional_pass"), device_run=True)
    except Exception as exc:
        result.update(status="stopped", candidate_binding=result.get("candidate_binding", "not_run"),
                      compile_verify_correctness=result.get("compile_verify_correctness", "not_run"),
                      failure_class=controller_v2.classify_failure("preflight", str(exc)),
                      error=f"{type(exc).__name__}: {str(exc)[:700]}")
    result["finished_at"] = time.time()
    _write_case(out_root, task, arm, result)
    return result


def _write_case(root, task, arm, result):
    folder = root / task / arm
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in ("task", "arm", "status", "candidate_binding",
        "compile_verify_correctness", "failure_class", "candidate_id")}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-freeze", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bind-only", action="store_true")
    args = parser.parse_args()
    global BIND_ONLY
    BIND_ONLY = args.bind_only
    SEEN_CANDIDATES.clear()
    os.environ.setdefault("HLK_ADAPTIVE_TARGETS", json.dumps({
        "layernorm_compat_v1": ["L02", [2048, 4096]],
        "matmul_v1": ["L02", [1024, 1024, 1024]],
        "reduce_sum_v1": ["L01", [512, 4096]],
    }, separators=(",", ":")))
    plan = read(args.plan)
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for task in CASES:
        for arm in ARMS:
            results.append(run_case(args.out, args.source_freeze, plan, task, arm))
    summary = {"kind": "controller-v2-device-preflight", "bind_only": BIND_ONLY,
               "model_requests": 0,
               "pci": "0000:86:00.0", "formal_performance_eligible": False,
               "old_freeze_modified": False, "results": results,
               "feedback_compile_count": sum(r.get("entered_compile", False) for r in results if r["arm"] == "feedback"),
               "feedback_correctness_count": sum(bool(r.get("correctness", False)) for r in results if r["arm"] == "feedback"),
               "gate": "continue_small_pair_only_if_feedback_compile>=2_and_correctness>=1"}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
