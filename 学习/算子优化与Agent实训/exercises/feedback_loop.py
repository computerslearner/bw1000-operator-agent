"""第 7 课：把 decide、评测工具、历史状态和预算串成闭环。"""
import argparse
import json
from pathlib import Path
import time

from .agent import ALLOWED_BLOCKS, decide
from .evaluate import evaluate_candidate
from .search import best_report


def _validate_decision(decision):
    if not isinstance(decision, dict) or type(decision.get("block")) is not int:
        raise ValueError("策略必须返回包含整数 block 的字典")
    if decision["block"] not in ALLOWED_BLOCKS:
        raise ValueError("策略返回了不允许的 block")
    return {"block": decision["block"],
            "reason": str(decision.get("reason", ""))[:1000]}


def _save(path, state):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def run_loop(*, evaluate=evaluate_candidate, policy=decide, candidates=None,
             budget=3, task="relu", n=1048576, target="exercises",
             output, timeout=180):
    """每次尝试都保存轨迹；错误和超时占预算，最好结果单独计算。"""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget 必须为正整数")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"拒绝覆盖已有轨迹：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    if candidates is not None:
        allowed = tuple(candidates)
        if not allowed:
            raise ValueError("candidates 不能为空")
    else:
        allowed = ALLOWED_BLOCKS
    state = {"status": "running", "budget": budget, "attempts": 0,
             "task": task, "n": n, "target": target,
             "reports": history, "best": None,
             "policy": getattr(policy, "__module__", "custom") + "." + getattr(policy, "__name__", "policy")}
    _save(output, state)
    work = output.parent / (output.stem + "-attempts")
    work.mkdir(exist_ok=False)
    try:
        for index in range(budget):
            started = time.perf_counter()
            decision = None
            try:
                decision = policy(history, budget - index)
                if decision is None:
                    state["stop_reason"] = "policy returned None"
                    break
                decision = _validate_decision(decision)
                if decision["block"] not in allowed:
                    raise ValueError("策略返回的 block 不在本轮候选集合")
                report = dict(evaluate(
                    decision["block"], task=task, n=n, target=target,
                    output=work / f"{index:02d}.json", timeout=timeout,
                ))
                report.update(decision, candidate=decision["block"])
            except StopIteration:
                break
            except Exception as error:
                report = {"status": "error", "correct": False,
                          "error": str(error)}
                if isinstance(decision, dict):
                    report.update(decision)
            report["attempt"] = index + 1
            report["attempt_seconds"] = time.perf_counter() - started
            history.append(report)
            state.update(attempts=len(history), best=best_report(history))
            _save(output, state)
    except BaseException:
        state["status"] = "failed"
        state["best"] = best_report(history)
        _save(output, state)
        raise
    state["status"] = "ok"
    state["best"] = best_report(history)
    _save(output, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--task", choices=("relu", "reduce_sum", "add_relu"), default="relu")
    parser.add_argument("--n", type=int, default=1048576)
    parser.add_argument("--target", choices=("exercises", "solutions"), default="exercises")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    state = run_loop(**vars(args))
    print(json.dumps({"status": state["status"], "attempts": state["attempts"],
                      "best": state["best"]}, ensure_ascii=False))
    raise SystemExit(0 if state["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
