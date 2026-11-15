"""第 7 课：搜索预算与正确候选保留，不依赖 GPU 或模型。"""
import math


def best_report(reports):
    valid = [r for r in reports
             if r.get('status') == 'ok' and r.get('correct') is True
             and type(r.get('latency_ms')) in (float, int)
             and math.isfinite(r['latency_ms']) and r['latency_ms'] > 0]
    return min(valid, key=lambda r: r['latency_ms']) if valid else None


def search(candidates, evaluate, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError('budget 必须为正整数')
    reports = []
    for candidate in candidates:
        if len(reports) >= budget:
            break
        try:
            report = dict(evaluate(candidate))
        except Exception as error:
            report = dict(status='error', correct=False, error=str(error))
        report['candidate'] = candidate
        reports.append(report)
    return reports
