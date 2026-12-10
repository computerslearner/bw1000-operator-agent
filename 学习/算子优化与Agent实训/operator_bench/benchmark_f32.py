"""weekly-v2.0 timing for the three new operators.

This entry is intentionally separate from the historical FP16 benchmark.py.
It records the v2.0 Event and wall protocols without relabeling old results.
"""

import argparse
import hashlib
import json
import statistics
import time
import random
import csv
import math
from datetime import datetime, timezone
from pathlib import Path

import torch

from .advanced_f32_check import SHAPES, _inputs, _reference, _call, ATOL_RTOL, check_f32, MATMUL_BK, MATMUL_LAYOUT
from .advanced_f32_cuda import load_advanced_f32_cuda
from .advanced_f32_reference import configure_cuda_precision

PAIRED_TASKS = {"residual_rms_norm": "OP08", "matmul_bias_silu": "OP07", "layer_norm": "OP05", "matmul_f32": "OP06", "matmul_f32_tiled": "OP06", "matmul_f32_bk16": "OP06", "matmul_f32_bk32": "OP06", "matmul_f32_row_bk16": "OP06", "matmul_f32_row_bk32": "OP06", "softmax_f32": "OP03", "rmsnorm_f32": "OP04"}
F16_TASKS = ("matmul_bias_silu", "residual_rms_norm")


def _shape_label(task, shape_id):
    if task == "layer_norm":
        return ("R01", "R02", "R04")[shape_id]
    if task == "matmul_bias_silu":
        return ("G01", "G02", "G06")[shape_id]
    if task == "residual_rms_norm":
        return ("R01", "R02", "R06")[shape_id]
    return ("G" if PAIRED_TASKS[task] == "OP06" else "R") + f"{shape_id + 1:02d}"


def _event_measure(fn, warmup=20, samples=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(samples)]
    for event in starts + ends:
        event.record()
    torch.cuda.synchronize()
    values = []
    for start, end in zip(starts, ends):
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000.0)
    return {
        "samples_us": values,
        "median_us": statistics.median(values),
        "p90_us": sorted(values)[max(0, (9 * len(values) + 9) // 10 - 1)],
        "warmup": warmup,
        "samples": samples,
    }


def _wall_measure(fn, warmup=20, groups=5, repeats=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    values = []
    totals = []
    for _ in range(groups):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
        total_us = (time.perf_counter() - start) * 1e6
        totals.append(total_us)
        values.append(total_us / repeats)
    return {
        "group_mean_us": values,
        "group_total_us": totals,
        "median_us": statistics.median(values),
        "p90_us": sorted(values)[max(0, (9 * len(values) + 9) // 10 - 1)],
        "warmup": warmup,
        "groups": groups,
        "repeats": repeats,
    }


def _input_hash(args):
    digest = hashlib.sha256()
    for tensor in args:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _paired_round(candidate, reference, scheduler):
    """Save seeded order per Event pair and per wall group pair."""
    functions = {"candidate": candidate, "reference": reference}
    records = {name: {} for name in functions}
    schedule = {}
    for metric, count, repeats in (("event", 50, 1), ("wall", 5, 50)):
        for fn in functions.values():
            for _ in range(20):
                fn()
        torch.cuda.synchronize()
        # Initialize both reusable timing events before any timed sample.
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        end.record()
        end.synchronize()
        values = {name: [] for name in functions}
        totals = {name: [] for name in functions}
        schedule[metric] = []
        for _ in range(count):
            order = list(functions)
            scheduler.shuffle(order)
            schedule[metric].append(order)
            for name in order:
                fn = functions[name]
                if metric == "event":
                    start.record()
                    fn()
                    end.record()
                    end.synchronize()
                    value = start.elapsed_time(end) * 1000.0
                else:
                    torch.cuda.synchronize()
                    before = time.perf_counter()
                    for _ in range(repeats):
                        fn()
                    torch.cuda.synchronize()
                    total = (time.perf_counter() - before) * 1e6
                    totals[name].append(total)
                    value = total / repeats
                values[name].append(value)
        for name in functions:
            key = "samples_us" if metric == "event" else "group_mean_us"
            records[name][metric] = {
                key: values[name], "median_us": statistics.median(values[name]),
                "p90_us": sorted(values[name])[math.ceil(.9 * count) - 1], "warmup": 20,
            }
            if metric == "wall":
                records[name][metric].update(group_total_us=totals[name], groups=count, repeats=repeats)
            else:
                records[name][metric]["samples"] = count
    return dict(records, pair_order=schedule)


def _measure_f16_stages(task, module, args, block, rounds, inputs_dir=None, shape_id=0, seed=2026):
    """Separate standalone operations, never additive full-call latency pieces."""
    from .advanced_f32_reference import ref_matmul_bias_silu_stages, ref_residual_rms_norm_stages
    label = _shape_label(task, shape_id)
    directory = Path(inputs_dir) if inputs_dir else None
    primary = directory / f"{label}-random-{seed}.pt" if directory else None
    if task == "matmul_bias_silu":
        a, b, bias = args
        c, d, _ = ref_matmul_bias_silu_stages(a, b, bias)
        canonical = (c, d)
        canonical_file = directory / f"{label}-reference_C_D-{seed}.pt" if directory else None
        origin = "A/B original; C/D precomputed once by the IEEE reference"

        def reference_silu():
            z = d.float()
            return (z * torch.sigmoid(z)).half()

        stages = [
            ("matmul_to_C", "mbs_matmul", (a, b), lambda: module.mbs_matmul(a, b, block),
             lambda: (a.float() @ b.float()).half(), "(A.float() @ B.float()).half()", [(primary, 0, "A"), (primary, 1, "B")]),
            ("bias_to_D", "mbs_bias", (c, bias), lambda: module.mbs_bias(c, bias, block),
             lambda: (c.float() + bias.float()).half(), "(C.float() + bias.float()).half()", [(canonical_file, 0, "C"), (primary, 2, "bias")]),
            ("silu_to_Y", "mbs_silu", (d,), lambda: module.mbs_silu(d, block),
             reference_silu, "(D.float() * sigmoid(D.float())).half()", [(canonical_file, 1, "D")]),
        ]
    else:
        x, residual, gamma = args
        u, _ = ref_residual_rms_norm_stages(x, residual, gamma)
        canonical = (u,)
        canonical_file = directory / f"{label}-reference_U-{seed}.pt" if directory else None
        origin = "X/residual original; U precomputed once by the FP32-add then FP16-round reference"

        def reference_norm():
            v = u.float()
            q = (v * v).mean(-1, keepdim=True)
            return (v * torch.rsqrt(q + 1e-5) * gamma.float()).half()

        stages = [
            ("residual_to_U", "rrn_add", (x, residual), lambda: module.rrn_add(x, residual, block),
             lambda: (x.float() + residual.float()).half(), "(X.float() + residual.float()).half()",
             [(primary, 0, "X"), (primary, 1, "residual")]),
            ("rmsnorm_to_Y", "rrn_norm", (u, gamma), lambda: module.rrn_norm(u, gamma, block),
             reference_norm, "(U.float() * rsqrt(mean(U.float()**2)+1e-5) * gamma.float()).half()",
             [(canonical_file, 0, "U"), (primary, 2, "gamma")]),
        ]
    # Archive the exact canonical stage inputs before timing; these copies and
    # filesystem operations stay outside every Event/wall sampling interval.
    if canonical_file:
        saved_args = tuple(t.detach().cpu() for t in canonical)
        if canonical_file.exists():
            saved = torch.load(canonical_file, map_location="cpu", weights_only=True)
            if len(saved) != len(saved_args) or any(a.dtype != b.dtype or a.shape != b.shape or
                    not torch.equal(a.contiguous().view(torch.uint8), b.view(torch.uint8))
                    for a, b in zip(saved, saved_args)):
                raise ValueError(f"Saved stage input differs: {canonical_file}")
        else:
            canonical_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(saved_args, canonical_file)
    reports = []
    scheduler = random.Random(17)
    for phase, entry, inputs, candidate, reference, expression, snapshots in stages:
        start = time.perf_counter()
        before = tuple(t.clone() for t in inputs)
        expected, result = reference(), candidate()
        torch.testing.assert_close(result, expected, atol=1e-3, rtol=1e-3)
        records = [dict(_paired_round(candidate, reference, scheduler), round_id=i) for i in range(rounds)]
        timing = {}
        for name in ("candidate", "reference"):
            events = [value for record in records for value in record[name]["event"]["samples_us"]]
            wall = [value for record in records for value in record[name]["wall"]["group_mean_us"]]
            timing[name] = dict(event_single_us=statistics.median(events), wall_group_mean_us=statistics.median(wall))
        if any(not torch.equal(actual.view(torch.uint8), saved.view(torch.uint8)) for actual, saved in zip(inputs, before)):
            raise AssertionError("standalone stage modified an input")
        reports.append(dict(phase_id=phase, candidate_entry=entry, reference_expression=expression,
            input_sha256=_input_hash(inputs), input_shapes=[list(t.shape) for t in inputs], output_shape=list(expected.shape),
            numeric_profile="F16-RND-v1", input_origin=origin,
            input_snapshots=[dict(file=str(path) if path else None, tensor_index=index, name=name)
                             for path, index, name in snapshots],
            scope="standalone call including its own validation, device guard and output allocation; not additive full-call pieces",
            timing=timing, rounds=records, measurement_cost_seconds=time.perf_counter()-start))
    return reports


def _write_raw_csv(path, report, groups, phase_column=False):
    with path.open("x", newline="", encoding="utf-8") as handle:
        fields = ["run_id", "task_id", "numeric_profile", "shape_id", "seed", "device_id",
                  "candidate_id", "implementation", "metric", "round_id", "sample_id",
                  "inner_repeats", "elapsed_us", "group_total_us", "spec_version",
                  "timing_protocol_id", "tolerance_version"]
        if phase_column:
            fields.append("phase")
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        atol, rtol = ATOL_RTOL[report["task"]]
        tolerance = report["task_id"] + "-" + report["numeric_profile"] + "-provisional-atol" + str(atol) + "-rtol" + str(rtol)
        for phase, rounds in groups:
            for record in rounds:
                for implementation in ("candidate", "reference"):
                    for metric, key, repeats in (("event", "samples_us", 1), ("wall", "group_mean_us", 50)):
                        timing = record[implementation][metric]
                        for index, elapsed in enumerate(timing[key]):
                            row = {name: report[name] for name in ("run_id", "task_id", "numeric_profile",
                                   "shape_id", "seed", "candidate_id", "spec_version", "timing_protocol_id")}
                            row.update(device_id=report["device"], implementation=implementation,
                                metric="event_single_us" if metric == "event" else "wall_group_mean_us",
                                round_id=record["round_id"], sample_id=index, inner_repeats=repeats,
                                elapsed_us=elapsed, group_total_us=timing["group_total_us"][index] if metric == "wall" else "",
                                tolerance_version=tolerance)
                            if phase_column:
                                row["phase"] = phase
                            writer.writerow(row)


@torch.inference_mode()
@torch.autocast(device_type="cuda", enabled=False)
def evaluate(task="layer_norm", shape_id=0, block=256, seed=2026, target="exercises", rounds=3, inputs_dir=None):
    if task not in SHAPES:
        raise ValueError(f"未知 F32 任务: {task}")
    if rounds < 1:
        raise ValueError("rounds 必须为正数")
    if not 0 <= shape_id < len(SHAPES[task]):
        raise ValueError("非法 shape_id")
    precision_settings = configure_cuda_precision()
    shape = SHAPES[task][shape_id]
    compile_start = time.perf_counter()
    module = load_advanced_f32_cuda(target)
    compile_seconds = time.perf_counter() - compile_start
    validation = check_f32(target=target, device="cuda", task=task, block=block,
                           inputs_dir=inputs_dir) if task in PAIRED_TASKS else None
    args = _inputs(task, shape, seed, "cuda")
    expected = _reference(task, args)
    result = _call(task, module, args, block)
    torch.cuda.synchronize()
    atol, rtol = ATOL_RTOL[task]
    torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)
    candidate = lambda: _call(task, module, args, block)
    reference = lambda: _reference(task, args)
    # Event and wall runs are separate. Candidate/reference are both measured
    # under the same protocol; the order is fixed by scheduling_seed=17.
    round_records = []
    scheduler = random.Random(17)
    for round_id in range(rounds):
        if task in PAIRED_TASKS:
            round_records.append(dict(_paired_round(candidate, reference, scheduler),
                                      round_id=round_id))
            continue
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
    event_candidate_samples = [
        value for record in round_records for value in record["candidate"]["event"]["samples_us"]
    ]
    event_reference_samples = [
        value for record in round_records for value in record["reference"]["event"]["samples_us"]
    ]
    wall_candidate_samples = [
        value for record in round_records for value in record["candidate"]["wall"]["group_mean_us"]
    ]
    wall_reference_samples = [
        value for record in round_records for value in record["reference"]["wall"]["group_mean_us"]
    ]
    stages = _measure_f16_stages(task, module, args, block, rounds, inputs_dir, shape_id, seed) if task in F16_TASKS else []
    source = Path(__file__).resolve().parents[1] / target / "advanced_f32_cuda.cu"
    return {
        "status": "provisional_pass" if task in PAIRED_TASKS else "ok",
        "correct": True,
        "task": task,
        "numeric_profile": "F16-RND-v1" if task in F16_TASKS else "F32-v1",
        "shape_id": shape_id,
        "shape": list(shape),
        "block": block,
        "tile": 16 if task == "matmul_f32_tiled" or task in MATMUL_BK else None,
        "bm": 16 if task == "matmul_f32_tiled" or task in MATMUL_BK else None,
        "bn": 16 if task == "matmul_f32_tiled" or task in MATMUL_BK else None,
        "bk": MATMUL_BK.get(task, 16 if task == "matmul_f32_tiled" else None),
        "load_layout": MATMUL_LAYOUT.get(task),
        "seed": seed,
        "target": target,
        "implementation_kind": "cuda_separated_baseline" if task in F16_TASKS else "cuda_single_kernel",
        "reference_implementation_kind": "pytorch_reference",
        "input_sha256": _input_hash(args),
        "precision_settings": precision_settings,
        "event_single_us": statistics.median(event_candidate_samples),
        "event_speedup": statistics.median(event_reference_samples) / statistics.median(event_candidate_samples),
        "wall_group_mean_us": statistics.median(wall_candidate_samples),
        "wall_speedup": statistics.median(wall_reference_samples) / statistics.median(wall_candidate_samples),
        "candidate_timing": {"event_samples_us": event_candidate_samples, "wall_group_mean_us": wall_candidate_samples},
        "reference_timing": {"event_samples_us": event_reference_samples, "wall_group_mean_us": wall_reference_samples},
        "rounds": round_records,
        "stage_timings": stages,
        "timing_protocol_id": (f"weekly-v2.0-{PAIRED_TASKS[task].lower()}-paired-diagnostic-v1" if task in PAIRED_TASKS
                               else "weekly-v2.0-diagnostic-3round-shape"),
        "aggregation": "pooled raw samples median; separate per-round summaries",
        "scheduling_seed": 17,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "compile_or_load_seconds": compile_seconds,
        "validation": validation,
        "tolerance_status": "provisional",
        "autocast_enabled": torch.is_autocast_enabled(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "timing_scope": "normal call including output and intermediate allocation",
        "note": "开发测量；正式排名仍需按v2.0完整记录与冻结协议复核",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(SHAPES), default="layer_norm")
    parser.add_argument("--shape-id", type=int, default=0)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", required=True)
    args = vars(parser.parse_args())
    output = Path(args.pop("output"))
    if output.exists():
        parser.error("输出已存在；请为新观测使用独立路径，不能覆盖旧数据")
    prefix = ("residual-rmsnorm" if args["task"] == "residual_rms_norm" else
              "matmul-bias-silu" if args["task"] == "matmul_bias_silu" else
              "layernorm" if args["task"] == "layer_norm" else
              "matmul-f32" if PAIRED_TASKS.get(args["task"]) == "OP06" else args["task"].removesuffix("_f32"))
    args["inputs_dir"] = str(output.parent / (prefix + "-inputs")) if args["task"] in PAIRED_TASKS else None
    try:
        report = evaluate(**args)
        code = 0
    except Exception as error:
        report = {"status": "error", "correct": False, "error": str(error), **args}
        code = 1
    output.parent.mkdir(parents=True, exist_ok=True)
    if args["task"] in PAIRED_TASKS and report.get("correct"):
        source = Path(__file__).resolve().parents[1] / args["target"] / "advanced_f32_cuda.cu"
        snapshot = output.parent / "sources" / (report["source_sha256"] + ".cu")
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        if not snapshot.exists():
            snapshot.write_bytes(source.read_bytes())
        report.update(task_id=PAIRED_TASKS[args["task"]], shape_id=_shape_label(args["task"], args["shape_id"]),
                      spec_version="weekly-v2.0", run_id=output.stem,
                      candidate_id=args["task"] + ("-b" if PAIRED_TASKS[args["task"]] == "OP06" else "-baseline-b") + str(args["block"]),
                      recorded_at=datetime.now(timezone.utc).isoformat(),
                      source_snapshot=str(snapshot), validation_status="provisional_pass")
        csv_path = output.with_suffix(".csv")
        _write_raw_csv(csv_path, report, [("full_call", report["rounds"])])
        report["raw_csv"] = str(csv_path)
        if report["stage_timings"]:
            stage_csv = output.with_name(output.stem + "-stages.csv")
            _write_raw_csv(stage_csv, report, [(p["phase_id"], p["rounds"]) for p in report["stage_timings"]], phase_column=True)
            report["stage_raw_csv"] = str(stage_csv)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("status", "correct", "task", "shape", "wall_group_mean_us", "wall_speedup")
                      if k in report}, ensure_ascii=False))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
