"""Capture one reviewed operator only; profiler times are never normal rankings."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from operator_bench.advanced_cuda import load_advanced_cuda
from operator_bench.cuda import load_cuda
from .operator_comparison import VARIANTS


ROOT = Path(__file__).resolve().parents[1]


def load_matmul_f32_profile_inputs(shape_id, seed, inputs_dir=None):
    """Require the archived v2.0 case, rejecting changed bytes or layouts."""
    from operator_bench.advanced_f32_check import MATMUL_SHAPES, _inputs
    if not 0 <= shape_id < len(MATMUL_SHAPES) or seed not in (2026, 2027):
        raise ValueError('F32 profile requires shape-id 0..7 and seed 2026/2027')
    directory = Path(inputs_dir) if inputs_dir else ROOT / 'results/learning/11_v2_f32/matmul-f32-inputs'
    path = directory / f'G{shape_id + 1:02d}-random-{seed}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected = _inputs('matmul_f32', MATMUL_SHAPES[shape_id], seed, 'cpu')
    if not isinstance(saved, (tuple, list)) or len(saved) != 2:
        raise ValueError('archived MatMul input must contain A and B')
    for actual, original in zip(saved, expected):
        if (not isinstance(actual, torch.Tensor) or actual.dtype != torch.float32 or
                actual.device.type != 'cpu' or actual.shape != original.shape or
                not actual.is_contiguous() or
                not torch.equal(actual.view(torch.uint8), original.view(torch.uint8))):
            raise ValueError('archived input differs from the registered FP32 case')
    return tuple(saved), path


def _capture(fn, label, iterations, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with torch.cuda.profiler.profile():
        torch.cuda.nvtx.range_push(label)
        try:
            for _ in range(iterations):
                fn()
            torch.cuda.synchronize()
        finally:
            torch.cuda.nvtx.range_pop()


@torch.autocast(device_type='cuda', enabled=False)
def _profile_matmul_f32(args):
    from operator_bench.advanced_f32_check import MATMUL_SHAPES, MATMUL_BK, MATMUL_LAYOUT, _check_matmul_case
    from operator_bench.advanced_f32_cuda import load_advanced_f32_cuda
    from operator_bench.advanced_f32_reference import configure_cuda_precision, ref_matmul_f32
    if args.variant not in ('naive', 'tiled', 'bk16', 'bk32', 'row_bk16', 'row_bk32', 'reference'):
        raise ValueError('unsupported FP32 MatMul profile variant')
    metadata_path = Path(args.metadata) if args.metadata else None
    if metadata_path and metadata_path.exists():
        raise FileExistsError(f'cannot overwrite capture metadata: {metadata_path}')
    cpu_args, path = load_matmul_f32_profile_inputs(args.shape_id, args.seed)
    settings = configure_cuda_precision()
    module = load_advanced_f32_cuda()
    task = {'naive': 'matmul_f32', 'tiled': 'matmul_f32_tiled',
            'bk16': 'matmul_f32_bk16', 'bk32': 'matmul_f32_bk32',
            'row_bk16': 'matmul_f32_row_bk16', 'row_bk32': 'matmul_f32_row_bk32'}.get(args.variant)
    function = (lambda a, b: getattr(module, task)(a, b, 256)) if task else ref_matmul_f32
    validation = _check_matmul_case(function, cpu_args, 'cuda', path)
    gpu_args = tuple(t.cuda() for t in cpu_args)
    _capture(lambda: function(*gpu_args), f'oplab:OP06:F32-v1:G{args.shape_id + 1:02d}:{args.variant}',
             args.iterations, warmup=20)
    for actual, original in zip(gpu_args, cpu_args):
        if not torch.equal(actual.cpu().view(torch.uint8), original.view(torch.uint8)):
            raise AssertionError('profile workload changed an input')
    source_files = ['exercises/advanced_f32_cuda.cu', 'exercises/profile_one.py',
                    'operator_bench/advanced_f32_reference.py', 'operator_bench/advanced_f32_check.py',
                    'operator_bench/advanced_f32_cuda.py']
    report = dict(status='provisional_pass', task_id='OP06', numeric_profile='F32-v1',
                  shape_id=f'G{args.shape_id + 1:02d}', shape=list(MATMUL_SHAPES[args.shape_id]),
                  variant=args.variant, candidate_id=task + '-b256' if task else 'pytorch-matmul-ieee',
                  bm=16 if task in MATMUL_LAYOUT else None,
                  bn=16 if task in MATMUL_LAYOUT else None,
                  bk=MATMUL_BK.get(task, 16 if args.variant == 'tiled' else None),
                  load_layout=MATMUL_LAYOUT.get(task),
                  iterations=args.iterations, warmup=20, seed=args.seed, input_file=str(path),
                  input_sha256=validation['input_sha256'], validation=validation,
                  precision_settings=settings, device=str(torch.cuda.get_device_properties(0)),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  source_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                 for name in source_files},
                  recorded_at=datetime.now(timezone.utc).isoformat(),
                  note='profiler capture only; excluded from normal timing rankings')
    if metadata_path:
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with metadata_path.open('x', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({key: report[key] for key in ('status', 'task_id', 'shape_id', 'variant', 'iterations', 'note')}))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tuple(VARIANTS) + ('matmul_f32',))
    parser.add_argument('--variant', required=True)
    parser.add_argument('--rows', type=int, default=256)
    parser.add_argument('--n', type=int, default=4096)
    parser.add_argument('--m', type=int, default=256)
    parser.add_argument('--k', type=int, default=2048)
    parser.add_argument('--out-n', type=int, default=256)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--shape-id', type=int, default=5, help='F32 MatMul: 0..7 -> G01..G08')
    parser.add_argument('--seed', type=int, default=2026, help='F32 archived input seed')
    parser.add_argument('--metadata', help='F32 capture metadata; refuses overwrite')
    args = parser.parse_args()
    if min(args.rows, args.n, args.m, args.k, args.out_n, args.iterations) < 1:
        parser.error('shape and iterations must be positive')
    if args.task == 'matmul_f32':
        _profile_matmul_f32(args)
        return
    variants = {label: (entry, block, tile) for label, entry, block, tile in VARIANTS[args.task]}
    if args.variant != 'reference' and args.variant not in variants:
        parser.error('variant not reviewed for selected task')
    advanced = args.task in ('softmax', 'rmsnorm', 'matmul')
    module = (load_advanced_cuda if advanced else load_cuda)('exercises')
    torch.manual_seed(17)
    if args.task == 'matmul':
        x = torch.randn((args.m, args.k), device='cuda', dtype=torch.float16)
        b = torch.randn((args.k, args.out_n), device='cuda', dtype=torch.float16)
        reference = lambda: (x.float() @ b.float()).half()
    elif args.task in ('softmax', 'rmsnorm'):
        x = torch.randn((args.rows, args.n), device='cuda', dtype=torch.float16)
        b = torch.randn((args.n,), device='cuda', dtype=torch.float16)
        reference = (lambda: torch.softmax(x.float(), dim=-1).half()) if args.task == 'softmax' else (
            lambda: torch.nn.functional.rms_norm(x.float(), (args.n,), b.float(), eps=1e-5).half())
    else:
        x = torch.randn((args.rows, args.n) if args.task == 'reduce_sum' else (args.n,), device='cuda')
        b = torch.randn_like(x)
        reference = (lambda: torch.sum(x, dim=-1, keepdim=True)) if args.task == 'reduce_sum' else (
            (lambda: torch.relu(x + b)) if args.task == 'add_relu' else (lambda: torch.relu(x)))
    if args.variant == 'reference':
        fn = reference
    else:
        entry, block, tile = variants[args.variant]
        if args.task == 'matmul':
            fn = (lambda: module.matmul_tiled(x, b, block, tile)) if entry == 'matmul_tiled' else (
                lambda: module.matmul(x, b, block))
        elif args.task in ('rmsnorm', 'add_relu'):
            fn = lambda: getattr(module, entry)(x, b, block)
        else:
            fn = lambda: getattr(module, entry)(x, block)
    before, b_before = x.clone(), b.clone()
    tolerance = (2e-2, 2e-2) if args.task == 'matmul' else (
        (5e-3, 5e-3) if advanced else ((1e-4, 1e-3) if args.task == 'reduce_sum' else (1e-5, 1e-6)))
    torch.testing.assert_close(fn(), reference(), rtol=tolerance[0], atol=tolerance[1])
    assert torch.equal(x, before) and torch.equal(b, b_before)
    _capture(fn, 'oplab:' + args.task + ':' + args.variant, args.iterations, warmup=10)
    print(json.dumps(dict(status='ok', task=args.task, variant=args.variant,
                          iterations=args.iterations, shape=list(x.shape),
                          note='profiler capture only; excluded from normal timing rankings')))


if __name__ == '__main__':
    main()
