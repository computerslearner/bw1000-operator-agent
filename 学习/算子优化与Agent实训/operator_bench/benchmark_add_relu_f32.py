"""weekly-v2.0 OP01 Add+ReLU timing, separate from the historical benchmark."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .advanced_f32_reference import configure_cuda_precision
from .basic_f32_check import SHAPES, _inputs
from .benchmark_f32 import _event_measure, _input_hash, _wall_measure
from .cuda import load_cuda, ROOT


@torch.inference_mode()
def evaluate(shape_id=0, block=256, seed=2026, target="exercises", rounds=3):
    if not 0 <= shape_id < len(SHAPES):
        raise ValueError("非法 shape_id")
    if rounds < 1:
        raise ValueError("rounds 必须为正数")
    precision_settings = configure_cuda_precision()
    module = load_cuda(target)
    n = SHAPES[shape_id]
    a, b = _inputs(n, seed, "cuda")
    expected = torch.relu(a + b)
    result = module.add_relu(a, b, block)
    torch.cuda.synchronize()
    torch.testing.assert_close(result, expected, atol=1e-6, rtol=1e-6)
    candidate = lambda: module.add_relu(a, b, block)
    reference = lambda: torch.relu(a + b)
    round_records = []
    for round_id in range(rounds):
        candidate_first = ((17 + round_id) % 2) == 1
        functions = (("candidate", candidate), ("reference", reference))
        if not candidate_first:
            functions = tuple(reversed(functions))
        event = {name: _event_measure(fn) for name, fn in functions}
        wall = {name: _wall_measure(fn) for name, fn in functions}
        round_records.append({
            "round_id": round_id,
            "order": [name for name, _ in functions],
            "candidate": {"event": event["candidate"], "wall": wall["candidate"]},
            "reference": {"event": event["reference"], "wall": wall["reference"]},
        })
    candidate_events = [v for r in round_records for v in r["candidate"]["event"]["samples_us"]]
    reference_events = [v for r in round_records for v in r["reference"]["event"]["samples_us"]]
    candidate_wall = [v for r in round_records for v in r["candidate"]["wall"]["group_mean_us"]]
    reference_wall = [v for r in round_records for v in r["reference"]["wall"]["group_mean_us"]]
    import statistics
    source = ROOT / target / "cuda_ops.cu"
    return {
        "status": "ok", "correct": True, "task": "add_relu", "numeric_profile": "F32-v1",
        "shape_id": shape_id, "shape": [n], "block": block, "seed": seed, "target": target,
        "implementation_kind": "cuda_fused_single_kernel",
        "reference_implementation_kind": "pytorch_separated",
        "input_sha256": _input_hash((a, b)), "precision_settings": precision_settings,
        "event_single_us": statistics.median(candidate_events),
        "event_speedup": statistics.median(reference_events) / statistics.median(candidate_events),
        "wall_group_mean_us": statistics.median(candidate_wall),
        "wall_speedup": statistics.median(reference_wall) / statistics.median(candidate_wall),
        "candidate_timing": {"event_samples_us": candidate_events, "wall_group_mean_us": candidate_wall},
        "reference_timing": {"event_samples_us": reference_events, "wall_group_mean_us": reference_wall},
        "rounds": round_records, "timing_protocol_id": "weekly-v2.0-diagnostic-3round-shape",
        "scheduling_seed": 17,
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
