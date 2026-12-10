"""第 5 周：固定协议对照 MatMul 的朴素、共享内存和寄存器复用路径。

运行（必须从课程根目录）：
    bash scripts/run_gpu.sh -m exercises.matmul_experiment \
        --output-dir results/learning/09_matmul_profile/run1

脚本只调用已有的 operator_bench.benchmark，先过正确性再保留 Event、wall
和五组原始样本。输出目录必须不存在，避免把不同环境的观测混在一起。
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SHAPES = (
    (128, 1024, 128),
    (256, 2048, 256),
    (512, 4096, 512),
    (257, 2051, 263),
)

# 这些名字对应研究假设，而不是凭名字声称已经超过 cuBLAS：
# naive：每线程一个输出，重复从 global memory 读 K；
# smem：已有 matmul_tiled(tile=0)，块内复用 shared-memory tile；
# reg：已有联合内核，tile=16/block=256，每线程累加多个输出。
VARIANTS = {
    "naive": {"task": "matmul", "block": 256, "tile": 0},
    "smem": {"task": "matmul_tiled", "block": 256, "tile": 0},
    "reg": {"task": "matmul_tiled", "block": 256, "tile": 16},
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def gpu_snapshot() -> dict:
    command = [
        "nvidia-smi",
        "--query-gpu=uuid,name,driver_version,memory.used,utilization.gpu,clocks.sm",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "unavailable": str(error)}


def percentile(values: list[float], fraction: float) -> float:
    """线性插值百分位；这里的样本是每组平均值，不冒充单次 kernel 样本。"""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("百分位不能作用于空样本")
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def run_one(
    output_dir: Path,
    variant_name: str,
    variant: dict,
    shape_index: int,
    m: int,
    k: int,
    n: int,
    timeout: float,
) -> dict:
    stem = f"{variant_name}-m{m}-k{k}-n{n}"
    report_path = output_dir / f"{stem}.json"
    command = [
        sys.executable,
        "-m",
        "operator_bench.benchmark",
        "--target",
        "exercises",
        "--task",
        variant["task"],
        "--m",
        str(m),
        "--k",
        str(k),
        "--out-n",
        str(n),
        "--block",
        str(variant["block"]),
        "--tile",
        str(variant["tile"]),
        "--timing-metric",
        "event",
        "--output",
        str(report_path),
    ]
    log_path = output_dir / f"{stem}.log"
    started = utc_now()
    with log_path.open("x", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if process.returncode != 0:
        raise RuntimeError(f"{stem} 失败，详见 {log_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "ok" or report.get("correct") is not True:
        raise RuntimeError(f"{stem} 未通过正确性门槛")
    candidate = report["candidate_timing"]
    reference = report["reference_timing"]
    for timing in (candidate, reference):
        if (timing["warmup"], timing["repeats"], timing["groups"]) != (10, 50, 5):
            raise RuntimeError(f"{stem} 计时协议不一致")
        for key in ("event_groups_ms", "wall_groups_ms"):
            values = timing[key]
            if len(values) != 5 or any(not math.isfinite(value) or value <= 0 for value in values):
                raise RuntimeError(f"{stem} 含无效原始计时")
    return {
        "variant": variant_name,
        "shape_index": shape_index,
        "m": m,
        "k": k,
        "n": n,
        "task": variant["task"],
        "block": variant["block"],
        "tile": variant["tile"],
        "candidate_event_median_us": candidate["event_ms"] * 1000,
        "candidate_event_p90_us": percentile(candidate["event_groups_ms"], 0.90) * 1000,
        "reference_event_median_us": reference["event_ms"] * 1000,
        "reference_event_p90_us": percentile(reference["event_groups_ms"], 0.90) * 1000,
        "candidate_wall_median_us": candidate["latency_ms"] * 1000,
        "candidate_wall_p90_us": percentile(candidate["wall_groups_ms"], 0.90) * 1000,
        "reference_wall_median_us": reference["latency_ms"] * 1000,
        "reference_wall_p90_us": percentile(reference["wall_groups_ms"], 0.90) * 1000,
        "event_speedup_vs_torch": report["speedup"] if report.get("timing_metric") == "event" else None,
        "source_sha256": report.get("source_sha256"),
        "started_utc": started,
        "ended_utc": utc_now(),
        "report": report_path.name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 必须是有限正数")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    source_path = ROOT / "exercises" / "advanced_cuda.cu"
    protocol = {
        "status": "running",
        "started_utc": utc_now(),
        "shapes": [list(shape) for shape in SHAPES],
        "variants": {name: VARIANTS[name] for name in args.variants},
        "seed": 17,
        "warmup": 10,
        "repeats": 50,
        "groups": 5,
        "timing_metric": "event",
        "wall_saved_separately": True,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "gpu_before": gpu_snapshot(),
        "python": sys.executable,
        "environment": {
            key: os.environ.get(key)
            for key in ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "TORCH_CUDA_ARCH_LIST", "MAX_JOBS")
        },
        "observations": [],
    }
    write_json(output_dir / "run-info.json", protocol)
    summary = []
    raw = []
    try:
        for shape_index, (m, k, n) in enumerate(SHAPES):
            for variant_name in args.variants:
                result = run_one(output_dir, variant_name, VARIANTS[variant_name], shape_index, m, k, n, args.timeout)
                protocol["observations"].append(result)
                summary.append({key: value for key, value in result.items() if key not in {"report", "source_sha256"}})
                report = json.loads((output_dir / result["report"]).read_text(encoding="utf-8"))
                for phase in ("candidate", "reference"):
                    timing = report[f"{phase}_timing"]
                    for group, (event, wall) in enumerate(
                        zip(timing["event_groups_ms"], timing["wall_groups_ms"]), start=1
                    ):
                        raw.append(
                            {
                                "variant": variant_name,
                                "shape_index": shape_index,
                                "m": m,
                                "k": k,
                                "n": n,
                                "phase": phase,
                                "group": group,
                                "event_ms": event,
                                "wall_ms": wall,
                            }
                        )
                print(
                    f"{variant_name:>5} [{m},{k}]x[{k},{n}] "
                    f"event={result['candidate_event_median_us']:.4f} us "
                    f"wall={result['candidate_wall_median_us']:.4f} us",
                    flush=True,
                )
                write_json(output_dir / "run-info.json", protocol)
        with (output_dir / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        with (output_dir / "group-timings.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(raw[0]))
            writer.writeheader()
            writer.writerows(raw)
        protocol["status"] = "ok"
    except BaseException as error:
        protocol.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        protocol["ended_utc"] = utc_now()
        write_json(output_dir / "run-info.json", protocol)


if __name__ == "__main__":
    main()
