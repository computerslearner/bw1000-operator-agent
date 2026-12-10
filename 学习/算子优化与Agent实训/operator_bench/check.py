"""python -m operator_bench.check 默认检查学生实现。"""
import argparse
import importlib
import torch
import json
from pathlib import Path
from .cuda import load_cuda


def check(target='exercises', device='cpu', task='relu', block=256, tile=0, inputs_dir=None):
    if tile != 0 and task != 'matmul_tiled':
        raise ValueError('显式 tile 只适用于 matmul_tiled')
    if task in ('matmul_f32', 'matmul_f32_tiled', 'matmul_f32_bk16', 'matmul_f32_bk32', 'matmul_f32_row_bk16', 'matmul_f32_row_bk32', 'softmax_f32', 'rmsnorm_f32', 'layer_norm', 'matmul_bias_silu', 'residual_rms_norm'):
        from .advanced_f32_check import check_f32
        return check_f32(target=target, device=device, task=task, block=block, inputs_dir=inputs_dir)
    if task in ('softmax', 'softmax_warp', 'rmsnorm', 'rmsnorm_warp', 'matmul', 'matmul_tiled'):
        from .advanced_check import check_advanced
        return check_advanced(target=target, device=device, task=task, block=block, tile=tile)
    module = load_cuda(target) if device == 'cuda' else importlib.import_module(target + '.reference')
    if task == 'reduce_sum_warp' and device != 'cuda':
        raise ValueError('reduce_sum_warp 需要 device=cuda')
    function = getattr(module, 'reduce_sum' if device == 'cpu' and task == 'reduce_sum_serial' else task)
    reduction = task.startswith('reduce_sum')
    checked = 0
    torch.manual_seed(7)
    for n in [0, 1, 31, 32, 33, 1000, 1003, 65536]:
        x = torch.randn((7, n) if reduction else (n,), device=device)
        for special in ['random', 'zero', 'alternating', 'large']:
            a = x.clone()
            if special == 'zero':
                a.zero_()
            elif special == 'alternating':
                a.reshape(-1)[::2] = -1
                a.reshape(-1)[1::2] = 1
            elif special == 'large':
                a *= 10000
            before = a.clone()
            b = torch.full_like(a, 0.25)
            b_before = b.clone()
            args = (a, b) if task == 'add_relu' else (a,)
            y = function(*args, block) if device == 'cuda' else function(*args)
            expected = torch.sum(a, dim=-1, keepdim=True) if reduction else (
                torch.relu(a + b) if task == 'add_relu' else torch.relu(a))
            assert y.shape == expected.shape and y.dtype == expected.dtype and y.device == expected.device
            # 归约存在累加顺序差异；绝对容差按规模与幅度约定，不能由候选改变。
            atol = 0.05 if special == 'large' and reduction else (1e-3 if reduction else 1e-6)
            torch.testing.assert_close(y, expected, rtol=1e-4 if reduction else 1e-5, atol=atol)
            assert torch.equal(a, before), '输入被修改'
            assert torch.equal(b, b_before), '第二个输入被修改'
            # 重复执行检查有无未初始化或同步错误。
            again = function(*args, block) if device == 'cuda' else function(*args)
            torch.testing.assert_close(again, y, rtol=0, atol=0)
            checked += 1
    return dict(status='ok', target=target, device=device, task=task, cases=checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target', choices=['exercises', 'solutions'], default='exercises')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--task', choices=['relu', 'reduce_sum', 'reduce_sum_warp', 'reduce_sum_serial', 'add_relu',
                                           'softmax', 'softmax_warp', 'rmsnorm', 'rmsnorm_warp',
                                           'matmul', 'matmul_tiled', 'matmul_f32', 'matmul_f32_tiled', 'matmul_f32_bk16', 'matmul_f32_bk32', 'matmul_f32_row_bk16', 'matmul_f32_row_bk32', 'layer_norm',
                                           'matmul_bias_silu', 'residual_rms_norm', 'softmax_f32', 'rmsnorm_f32'], default='relu')
    parser.add_argument('--block', type=int, default=256)
    parser.add_argument('--tile', type=int, default=0)
    parser.add_argument('--inputs-dir')
    parser.add_argument('--output')
    args = parser.parse_args()
    options = vars(args)
    output = options.pop('output')
    report = check(**options)
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(report if not output else {k: v for k, v in report.items() if k != 'case_results'})


if __name__ == '__main__':
    main()
