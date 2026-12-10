"""第 7 课前半：把一次 benchmark 变成可记录的结构化工具结果。"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_BLOCKS = (64, 128, 256, 512)
ALLOWED_TASKS = ("relu", "reduce_sum", "add_relu")


def _validate_inputs(block, task, n, timeout):
    if type(block) is not int or block not in ALLOWED_BLOCKS:
        raise ValueError("block 必须是 64、128、256 或 512")
    if task not in ALLOWED_TASKS:
        raise ValueError("task 不在课程允许列表中")
    if type(n) is not int or n < 1:
        raise ValueError("n 必须为正整数")
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout 必须为正数")


def evaluate_candidate(block, *, task="relu", n=1048576, target="exercises",
                       output, timeout=180, python=None):
    """运行一次真实 benchmark，返回成功、错误或超时的统一报告。"""
    _validate_inputs(block, task, n, timeout)
    if target not in ("exercises", "solutions"):
        raise ValueError("target 必须是 exercises 或 solutions")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有报告：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    executable = python or sys.executable
    command = [executable, "-m", "operator_bench.benchmark",
               "--target", target, "--task", task, "--n", str(n),
               "--block", str(block), "--output", str(output)]
    started = time.perf_counter()
    try:
        process = subprocess.run(command, cwd=ROOT, capture_output=True,
                                 text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        return {
            "status": "timeout", "correct": False, "candidate": block,
            "error": f"工具超过 {timeout:g} 秒",
            "stdout": error.stdout or "", "stderr": error.stderr or "",
            "command": command, "attempt_seconds": time.perf_counter() - started,
        }
    stdout, stderr = process.stdout or "", process.stderr or ""
    report = None
    if output.exists():
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            stderr += f"\n无法读取报告：{error}"
    if process.returncode != 0:
        report = report or {}
        report.update(status="error", correct=False, error=stderr[-4000:])
    elif report is None:
        report = {"status": "error", "correct": False,
                  "error": "benchmark 未生成有效 JSON 报告"}
    elif report.get("correct") is not True or report.get("status") != "ok":
        report.update(status="wrong", correct=False)
    report.update(candidate=block, command=command,
                  stdout=stdout[-4000:], stderr=stderr[-4000:],
                  attempt_seconds=time.perf_counter() - started)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--task", choices=ALLOWED_TASKS, default="relu")
    parser.add_argument("--n", type=int, default=1048576)
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = evaluate_candidate(**vars(args))
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report.get("status") == "ok" and report.get("correct") else 1)


if __name__ == "__main__":
    main()
