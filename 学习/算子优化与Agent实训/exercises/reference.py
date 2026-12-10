"""第 1 课作业。只改这里，测试默认不会读取 solutions。"""


def relu(x):
    """保持 shape/dtype/device，不修改输入，将负数置零。"""
    raise NotImplementedError('请手写 ReLU；先运行 python -m operator_bench.check --device cpu')


def reduce_sum(x):
    """二维输入沿最后一维求和，保留该维。"""
    raise NotImplementedError('请实现按行求和；不要把整个矩阵压成一个数')


def add_relu(a, b):
    """两个同形张量相加后 ReLU，不支持广播。"""
    raise NotImplementedError('请实现 Add+ReLU')
