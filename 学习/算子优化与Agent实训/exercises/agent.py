"""第 7 课：先用固定策略实现 decide，再接入模型。"""

ALLOWED_BLOCKS = (64, 128, 256, 512)


def decide(reports, remaining):
    """选择尚未尝试的合法 block；没有预算或候选时提前停止。"""
    if type(remaining) is not int or remaining <= 0:
        return None
    tried = set()
    for report in reports:
        if isinstance(report, dict):
            candidate = report.get("candidate", report.get("block"))
            if type(candidate) is int and candidate in ALLOWED_BLOCKS:
                tried.add(candidate)
    for block in ALLOWED_BLOCKS:
        if block not in tried:
            return {"block": block, "reason": "固定策略：选择尚未尝试的合法候选"}
    return None


def decide_matmul(reports, remaining):
    """独立的学生固定策略，先尝试中等 tile，再比较线程数与更大的 tile。"""
    if type(remaining) is not int or remaining <= 0:
        return None
    order = ((16, 256), (32, 128), (16, 128), (32, 64),
             (16, 64), (32, 256), (32, 512), (8, 64))
    tried = {(report.get('tile'), report.get('block')) for report in reports}
    for tile, block in order:
        if (tile, block) not in tried:
            return {'tile': tile, 'block': block,
                    'reason': '学生固定策略，按预设顺序测试尚未尝试的 tile/block'}
    return None
