"""第 7 课：候选管理与预算规则，不依赖 GPU 或模型。"""
import math


def _valid_latency(value):
    return (type(value) in (int, float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0)


def best_report(reports):
    """只在正确且计时有效的候选中选择最小 latency_ms。"""
    valid = [
        report for report in reports
        if isinstance(report, dict)
        and report.get("status") == "ok"
        and report.get("correct") is True
        and _valid_latency(report.get("latency_ms"))
    ]
    return min(valid, key=lambda report: report["latency_ms"]) if valid else None


def search(candidates, evaluate, budget):
    """依次评测候选；异常、错误答案和超时都保留并消耗预算。"""
    if type(budget) is not int or budget < 1:
        raise ValueError("budget 必须为正整数")
    reports = []
    for candidate in candidates:
        if len(reports) >= budget:
            break
        try:
            report = dict(evaluate(candidate))
        except Exception as error:
            report = {"status": "error", "correct": False, "error": str(error)}
        report["candidate"] = candidate
        reports.append(report)
    return reports
