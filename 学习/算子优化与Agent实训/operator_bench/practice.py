"""补充作业检查。python -m operator_bench.practice search 默认加载学生实现。"""
import argparse
import importlib
import math


def check_advanced(target):
    import torch
    from torch.nn.functional import rms_norm
    module = importlib.import_module(target + '.advanced')
    torch.manual_seed(23)
    for rows, cols in [(1, 1), (3, 5), (2, 33)]:
        gamma = torch.randn(cols)
        for x in [torch.zeros(rows, cols), torch.randn(rows, cols), torch.randn(rows, cols) + 10000]:
            torch.testing.assert_close(module.softmax(x), torch.softmax(x, dim=-1))
            torch.testing.assert_close(module.rmsnorm(x, gamma), rms_norm(x, (cols,), gamma, eps=1e-5))
    a = torch.tensor([[1., 2., 3.], [-1., 0., 2.]])
    b = torch.tensor([[2., 0.], [1., 3.], [0., -1.]])
    torch.testing.assert_close(module.matmul(a, b), torch.tensor([[4., 3.], [-2., -2.]]))
    print('扩展数学参考通过：稳定 Softmax、RMSNorm、非方阵 MatMul；这不是 CUDA 性能验收。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lesson', choices=['search', 'advanced'])
    parser.add_argument('--target', default='exercises', choices=['exercises', 'operator_bench', 'solutions'])
    args = parser.parse_args()
    if args.lesson == 'advanced':
        if args.target == 'operator_bench':
            parser.error('advanced 的参考目标是 solutions')
        check_advanced(args.target)
        return
    module = importlib.import_module(('operator_bench' if args.target == 'solutions' else args.target) + '.search')
    reports = [dict(status='wrong', correct=False, latency_ms=0.001),
               dict(status='ok', correct=True, latency_ms=3),
               dict(status='ok', correct=True, latency_ms=5),
               dict(status='ok', correct=True, latency_ms=math.nan)]
    assert module.best_report(reports)['latency_ms'] == 3
    assert module.best_report(reports[:1]) is None
    attempts = module.search([0, 1, 2], lambda i: reports[i], budget=2)
    assert len(attempts) == 2
    print('搜索作业通过：错误结果被过滤，失败消耗预算，最好正确版本保留。')


if __name__ == '__main__':
    main()
