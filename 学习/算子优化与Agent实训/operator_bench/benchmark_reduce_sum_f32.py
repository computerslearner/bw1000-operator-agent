"""weekly-v2.0 OP02 ReduceSum timing."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from .basic_reduce_f32_check import SHAPES, _inputs, ATOL, RTOL
from .benchmark_f32 import _event_measure, _input_hash, _wall_measure
from .cuda import load_cuda, ROOT


@torch.inference_mode()
def evaluate(shape_id=0, block=256, seed=2026, target="exercises", rounds=3):
    if not 0 <= shape_id < len(SHAPES):
        raise ValueError("非法 shape_id")
    if rounds < 1:
        raise ValueError("rounds 必须为正数")
    module = load_cuda(target)
    shape = SHAPES[shape_id]
    x = _inputs(shape, seed, "cuda")
    expected = torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)
    result = module.reduce_sum(x, block)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected, atol=ATOL, rtol=RTOL)
    candidate = lambda: module.reduce_sum(x, block)
    reference = lambda: torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)
    records = []
    for round_id in range(rounds):
        candidate_first = ((17 + round_id) % 2) == 1
        functions = (("candidate", candidate), ("reference", reference))
        if not candidate_first:
            functions = tuple(reversed(functions))
        event = {name: _event_measure(fn) for name, fn in functions}
        wall = {name: _wall_measure(fn) for name, fn in functions}
        records.append({
            "round_id": round_id,
            "order": [name for name, _ in functions],
            "candidate": {"event": event["candidate"], "wall": wall["candidate"]},
            "reference": {"event": event["reference"], "wall": wall["reference"]},
        })
    ce = [v for r in records for v in r["candidate"]["event"]["samples_us"]]
    re = [v for r in records for v in r["reference"]["event"]["samples_us"]]
    cw = [v for r in records for v in r["candidate"]["wall"]["group_mean_us"]]
    rw = [v for r in records for v in r["reference"]["wall"]["group_mean_us"]]
    source = ROOT / target / "cuda_ops.cu"
    return {
        "status": "ok", "correct": True, "task": "reduce_sum", "numeric_profile": "F32-v1",
        "shape_id": shape_id, "shape": list(shape), "block": block, "seed": seed, "target": target,
        "implementation_kind": "cuda_single_kernel",
        "reference_implementation_kind": "pytorch_reference",
        "input_sha256": _input_hash((x,)),
        "event_single_us": statistics.median(ce), "event_speedup": statistics.median(re) / statistics.median(ce),
        "wall_group_mean_us": statistics.median(cw), "wall_speedup": statistics.median(rw) / statistics.median(cw),
        "candidate_timing": {"event_samples_us": ce, "wall_group_mean_us": cw},
        "reference_timing": {"event_samples_us": re, "wall_group_mean_us": rw},
        "rounds": records, "timing_protocol_id": "weekly-v2.0-diagnostic-3round-shape", "scheduling_seed": 17,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "timing_scope": "normal call including output allocation",
        "note": "开发测量；正式排名仍需按v2.0完整记录与冻结协议复核",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape-id", type=int, default=0)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    output = Path(args.pop("output"))
    try:
        report, code = evaluate(**args), 0
    except Exception as error:
        report, code = {"status": "error", "correct": False, "error": str(error), **args}, 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
