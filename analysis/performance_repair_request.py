"""Issue exactly one bounded repair_performance request for one task."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.advisor import Advisor
from agent.controller_v2 import schema
from agent.generation import read
from agent.performance_repair import SYSTEM, performance_feedback, repair_prompt_context
from agent.v2_suite import CONFIG, service


TASKS = {
    "layernorm_compat_v1": {
        "shape": "L02", "dims": [2048, 4096], "mechanisms": ["row_cache"],
        "semantic": {"task": "layernorm_compat_v1", "inputs": 3, "outputs": 1,
            "shape_spec": {"shape": "L02", "dims": [2048, 4096]},
            "dtype": {"input": "fp16", "accum": "fp32", "output": "fp16"},
            "layout": "contiguous", "reduction_axis": 1,
            "math_ops": ["affine", "centered_variance", "mean", "rsqrt"],
            "output_writeback": "Y[row,col] exactly once"},
        "feedback": dict(parent_candidate="8760f256ceb51a3df34d6d43dd4d0ec12aebaf9452c861056b636644276930b4",
            candidate="a8ed2d4482f080e7fb581c7af26c43024278508f8887e94c562fdc3364a0b744",
            parent_median_us=32.3571, candidate_median_us=318.884,
            reference_iqr=.00198856, candidate_iqr=.00060959,
            graph={"changed_shapes": ["L02"], "candidate_graphs": "38df7b49..."},
            schedule_fingerprint="4c08363e45032745caab38cdd56973cec222c5e421e30b28d0f7ba6d29e56c85",
            F_median_us=32.3571, pytorch_median_us=255.39874,
            G0_candidate="1673d953b0874dbee2db3a191e9e24585fc03cecc5e4d4bd169b55c14e1d67ec",
            G0_median_us=82.87384, G0_speedup=3.07426379, G0_iqr=.00227),
        "schedule": {"threads": 256, "tile": [64], "vectorization": 1},
        "anchors": [
            {"id": "ln-kernel-launch", "file": "editable_kernel_body",
             "old_hash": "f0555e70ead5f0967ba4aa036396e23baa4745199f17fce70fff3cbc21bc20e2"},
            {"id": "ln-x-tile", "file": "editable_kernel_body",
             "old_hash": "b9db3896eef09c0aef6c95d167ba9042d120eed9101efa728b992e926368b1c2"},
        ],
    },
    "matmul_v1": {
        "shape": "L02", "dims": [1024, 1024, 1024], "mechanisms": ["mma"],
        "semantic": {"task": "matmul_v1", "inputs": 2, "outputs": 1,
            "shape_spec": {"shape": "L02", "dims": [1024, 1024, 1024]},
            "dtype": {"input": "fp16", "accum": "fp32", "output": "fp16"},
            "layout": "contiguous", "reduction_axis": "K",
            "math_ops": ["add", "multiply"], "output_writeback": "C[m,n] exactly once"},
        "feedback": dict(parent_candidate="b9cd9f4102301f835861ddd2b060189f5a2ade200b3f89903e5355d9fcf3b48f",
            candidate="b849cdcda256c6cd39000708bbd910b9c3eb50bbe98c0e5277129e1dda50bc50",
            parent_median_us=53.30426, candidate_median_us=276.1321,
            reference_iqr=.00085361, candidate_iqr=.00179439,
            graph={"changed_shapes": ["L02"], "candidate_graphs": "01ae481a..."},
            schedule_fingerprint="37d8b0eb521eddb3e111023a94ba65ed1a690c299706579f1c6bf3eec929efbb",
            F_median_us=53.30426, pytorch_median_us=85.81396,
            G0_candidate="1deb69c49fb4d41a8456f1ebbd2c1c8130f60e246c96abd49b03f45b14c7075d",
            G0_median_us=155.22348, G0_speedup=.55393667, G0_iqr=.00158),
        "schedule": {"threads": 256, "tile": [16, 16, 16], "mma": "mfma"},
        "anchors": [
            {"id": "mm-kernel-launch", "file": "editable_kernel_body",
             "old_hash": "177370f2490627c3e299c8ccf9de305d52fa1f663ca6f80de75eef313dd60fd9"},
        ],
    },
}


def run(task: str, out: Path, health_evidence: Path, generation_replay: Path):
    health = read(health_evidence); replay = read(generation_replay)
    if health.get("model_health_pass") is not True or health.get("generation_allowed") is not False:
        raise RuntimeError("health precondition failed; repair request blocked")
    if replay.get("passed") is not True or replay.get("model_requests") != 0:
        raise RuntimeError("generation schema replay precondition failed; repair request blocked")
    spec = TASKS[task]; out.mkdir(parents=True, exist_ok=False)
    (out / "preconditions.json").write_text(json.dumps({"health": health, "generation_replay": replay}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from agent.controller_v2 import fingerprint
    f = spec["feedback"]
    feedback = performance_feedback(task=task, shape=spec["shape"], pci="0000:86:00.0",
        parent_candidate=f["parent_candidate"], candidate=f["candidate"],
        parent_median_us=f["parent_median_us"], candidate_median_us=f["candidate_median_us"],
        reference_iqr=f["reference_iqr"], candidate_iqr=f["candidate_iqr"],
        device_graph_diff=f["graph"], semantic_contract_fingerprint=fingerprint(spec["semantic"]),
        execution_schedule_fingerprint=f["schedule_fingerprint"],
        hardware_evidence_ids=["bw1000-snapshot", "g0-pair"],
        F_median_us=f["F_median_us"], pytorch_median_us=f["pytorch_median_us"],
        source_hashes={"parent_F": "frozen", "G0": f["G0_candidate"], "candidate": "preflight"},
        G0_candidate=f["G0_candidate"], G0_median_us=f["G0_median_us"],
        G0_speedup=f["G0_speedup"], G0_iqr=f["G0_iqr"])
    feedback["feedback_vs_G0_speedup"] = f["G0_median_us"] / f["candidate_median_us"]
    feedback["feedback_vs_F_speedup"] = feedback["speedup"]
    packet = repair_prompt_context(feedback=feedback, parent_semantic=spec["semantic"],
        parent_schedule=spec["schedule"], hardware={"arch": "gfx936", "wave": 64,
        "cu": 80, "lds_limit": 65536, "register_limit": 65536,
        "static_mmac": "candidate graph evidence only"},
        mechanism_history=spec["mechanisms"],
        current_best_f={"candidate": "F", "median_us": f["F_median_us"]},
        pytorch_reference={"median_us": f["pytorch_median_us"]},
        editable_anchors=spec["anchors"], operator_skill=task+" performance repair",
        g0_reference={"candidate": f["G0_candidate"], "median_us": f["G0_median_us"],
                      "speedup_vs_pytorch": f["G0_speedup"], "iqr": f["G0_iqr"]})
    packet["performance_feedback_v1"] = feedback
    packet["route"] = "repair_performance"
    packet["stop_budget"] = "one request for this task"
    (out / "performance-feedback.json").write_text(json.dumps(feedback, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (out / "request-context.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    model = dict(read(CONFIG)["model"], max_tokens=2048, thinking_token_budget=384,
                 compact_vllm_json=True, temperature=0.2)
    advisor = Advisor(model, system=SYSTEM, response_schema=schema())
    started = time.monotonic()
    with service(CONFIG, str(out)):
        value, usage = advisor.propose(packet, out, 600)
    seconds = time.monotonic() - started
    (out / "model-usage.json").write_text(json.dumps({"usage": usage, "service_seconds": seconds,
        "model_requests": 1, "task": task}, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (out / "proposal.json").write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"task": task, "proposal": value, "usage": usage, "service_seconds": seconds}, ensure_ascii=False, indent=2))
    return value


def main():
    p=argparse.ArgumentParser();p.add_argument("task",choices=sorted(TASKS));p.add_argument("--out",type=Path,required=True)
    p.add_argument("--health-evidence",type=Path,required=True);p.add_argument("--generation-replay",type=Path,required=True)
    args=p.parse_args(); run(args.task,args.out.resolve(),args.health_evidence.resolve(),args.generation_replay.resolve())


if __name__ == "__main__": main()
