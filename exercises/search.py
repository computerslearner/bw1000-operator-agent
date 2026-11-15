"""第 7 课：不要 import solutions 或 operator_bench.search。"""


def best_report(reports):
    """仅在正确、计时有效的候选中挑最小耗时；没有则返回 None。"""
    raise NotImplementedError('先自己写过滤条件，考虑 NaN、错误候选和变慢版本')


def search(candidates, evaluate, budget):
    """所有尝试都占预算，包括编译失败和答案错误。"""
    raise NotImplementedError('请实现并复用 tests/test_core.py 的测试场景检查')
