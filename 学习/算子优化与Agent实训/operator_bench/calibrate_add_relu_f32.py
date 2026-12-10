"""OP01-only calibration evidence; never changes a tolerance or runs timing."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch

from .advanced_f32_reference import configure_cuda_precision
from .basic_f32_check import SHAPES, _inputs, _special_inputs
from .cuda import ROOT, load_cuda

ATOL = RTOL = 1e-6


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _bytes_equal(a, b):
    return torch.equal(a.contiguous().view(torch.uint8),
                       b.contiguous().view(torch.uint8))


def _one_call(fn, inputs):
    before = tuple(x.clone() for x in inputs)
    expected = torch.relu(before[0].clone() + before[1].clone())
    if not torch.isfinite(expected).all().item():
        return {'status': 'reference_error', 'reason': 'nonfinite reference'}, None
    try:
        actual = fn(*inputs)
        _sync(inputs[0].device)
    except Exception as error:
        return {'status': 'runtime_fail', 'reason': str(error)}, None
    if any(not _bytes_equal(x, old) for x, old in zip(inputs, before)):
        return {'status': 'interface_fail', 'reason': 'input bytes modified'}, actual
    if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
            or actual.dtype != expected.dtype or actual.device != expected.device
            or not actual.is_contiguous()):
        return {'status': 'interface_fail', 'reason': 'output interface mismatch'}, actual
    if any(actual.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
           for x in inputs):
        return {'status': 'interface_fail', 'reason': 'output aliases input'}, actual
    if not torch.isfinite(actual).all().item():
        return {'status': 'interface_fail', 'reason': 'nonfinite output'}, actual
    # Float64 evaluates the stated error formula without rounding the difference
    # back to FP32. This is diagnosis, never a replacement arithmetic reference.
    error = (actual.double() - expected.double()).abs()
    allowed = ATOL + RTOL * expected.double().abs()
    index = int(error.argmax().item())
    metrics = {
        'max_abs_error': error.flatten()[index].item(),
        'exceed_count': int((error > allowed).sum().item()),
        'worst_index': [index],
        'expected_at_worst': expected.flatten()[index].item(),
        'actual_at_worst': actual.flatten()[index].item(),
        'allowed_at_worst': allowed.flatten()[index].item(),
        'max_error_to_allowed_ratio': (error / allowed).max().item(),
    }
    report = {'status': 'provisional_pass', 'error_metrics': metrics}
    try:
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL,
                                   equal_nan=False, check_dtype=True, check_device=True)
        if metrics['exceed_count']:
            report.update(status='numeric_fail', reason='elementwise tolerance exceeded')
    except AssertionError:
        report.update(status='numeric_fail', reason='assert_close rejected output')
    return report, actual


def diagnose_call(fn, a, b):
    """Keep reference and candidate inputs independent, including byte checks."""
    report, _ = _one_call(fn, (a.clone(), b.clone()))
    return report


def check_lifecycle(fn, device='cpu'):
    a = torch.tensor([1., -1., 0., .25], device=device)
    b = torch.tensor([-2., 2., 0., .5], device=device)
    first_report, first = _one_call(fn, (a, b))
    if first_report['status'] != 'provisional_pass':
        return first_report
    saved = first.clone()
    addresses = (a.data_ptr(), b.data_ptr())
    a.fill_(.5)
    b.fill_(.5)
    second_report, _ = _one_call(fn, (a, b))
    if not _bytes_equal(first, saved):
        return {'status': 'interface_fail', 'reason': 'retained output overwritten'}
    second_report['same_input_addresses'] = addresses == (a.data_ptr(), b.data_ptr())
    return second_report


def calibration_cases():
    for i, n in enumerate(SHAPES, 1):
        for seed in (2026, 2027):
            yield {'case_id': f'A{i:02d}-ordinary-{seed}', 'shape_id': f'A{i:02d}',
                   'pattern': 'ordinary', 'seed': seed, 'inputs': _inputs(n, seed, 'cpu')}
    for pattern, shape_id, inputs in zip(('alternating', 'zero'), ('A04', 'A02'),
                                         _special_inputs('cpu')):
        yield {'case_id': shape_id + '-' + pattern, 'shape_id': shape_id,
               'pattern': pattern, 'seed': None, 'inputs': inputs}
    a, b = torch.zeros(1003), torch.zeros(1003)
    a[-1] = 1.
    yield {'case_id': 'A04-tail-only', 'shape_id': 'A04', 'pattern': 'tail_only',
           'seed': None, 'inputs': (a, b)}
    yield {'case_id': 'analytic-signs', 'shape_id': 'diagnostic-N5',
           'pattern': 'analytic', 'seed': None,
           'inputs': (torch.tensor([1., -1., .5, -.5, 0.]),
                      torch.tensor([-2., 2., .25, .25, 0.])),
           'hand_expected': torch.tensor([0., 1., .75, 0., 0.])}
    tiny = 2. ** -24
    yield {'case_id': 'analytic-near-zero', 'shape_id': 'diagnostic-N5',
           'pattern': 'analytic_near_zero', 'seed': None,
           'inputs': (torch.tensor([tiny, -tiny, .5, -.5, 0.]),
                      torch.tensor([-tiny, tiny, -.5 + tiny, .5 - tiny, tiny])),
           'hand_expected': torch.tensor([0., 0., tiny, 0., tiny])}


def _tail(a, b):
    y = torch.relu(a + b)
    y[-1] = 0.
    return y


def _mutate(a, b):
    y = torch.relu(a + b)
    a[0] += 1.
    return y


def controlled_errors(device):
    tail = next(c for c in calibration_cases() if c['pattern'] == 'tail_only')
    signs = next(c for c in calibration_cases() if c['case_id'] == 'analytic-signs')
    mutants = [
        ('omit_tail', _tail, tail),
        ('omit_relu', lambda a, b: a + b, signs),
        ('relu_before_add', lambda a, b: torch.relu(a) + torch.relu(b), signs),
        ('omit_b', lambda a, b: torch.relu(a), signs),
        ('wrong_dtype', lambda a, b: torch.relu(a + b).half(), signs),
        ('wrong_shape', lambda a, b: torch.relu(a + b).reshape(1, -1), signs),
        ('modify_input', _mutate, signs),
        ('nonfinite_output', lambda a, b: torch.full_like(a, float('nan')), signs),
    ]
    records = []
    for name, fn, case in mutants:
        result = diagnose_call(fn, *(x.to(device) for x in case['inputs']))
        records.append({'mutant': name, 'case_id': case['case_id'], **result,
                        'detected': result['status'] in ('numeric_fail', 'interface_fail')})
    # Both are safe Tensor-level faults, not unsafe or modified GPU kernels.
    for name in ('stale_output', 'overwrite_old_output'):
        cache = []
        def cached(a, b):
            y = torch.relu(a + b)
            if not cache:
                cache.append(y)
            elif name == 'overwrite_old_output':
                cache[0].copy_(y)
            return cache[0]
        result = check_lifecycle(cached, device)
        records.append({'mutant': name, 'case_id': 'same-address-lifecycle', **result,
                        'detected': result['status'] in ('numeric_fail', 'interface_fail')})
    return records


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def calibrate(output, plan_path):
    output, plan_path = Path(output), Path(plan_path)
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing observation')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if (plan['task_id'], plan['numeric_profile'], plan['atol'], plan['rtol']) != (
            'OP01', 'F32-v1', ATOL, RTOL):
        raise ValueError('Plan identity or starting tolerance mismatch')
    for source, digest in plan['source_sha256'].items():
        if _sha(ROOT / source) != digest:
            raise ValueError('Source changed after plan: ' + source)
    if _sha(output.parent / 'sources/weekly_spec_v2.md') != plan['spec_sha256']:
        raise ValueError('Specification snapshot changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    data_dir = output.parent / 'cases'
    data_dir.mkdir(exist_ok=False)
    started = time.perf_counter()
    settings = configure_cuda_precision()
    module = load_cuda('exercises')
    candidate = lambda a, b: module.add_relu(a, b, 256)
    records = []
    for case in calibration_cases():
        a_cpu, b_cpu = case['inputs']
        a, b = a_cpu.to('cuda'), b_cpu.to('cuda')
        reference = torch.relu(a.clone() + b.clone())
        if 'hand_expected' in case:
            torch.testing.assert_close(reference.cpu(), case['hand_expected'], atol=0, rtol=0)
        report, actual = _one_call(candidate, (a.clone(), b.clone()))
        trusted_report, trusted = _one_call(lambda a, b: torch.clamp(a + b, min=0),
                                           (a.clone(), b.clone()))
        fp64_rounded = torch.clamp(a_cpu.double() + b_cpu.double(), min=0).float()
        torch.testing.assert_close(reference.cpu(), fp64_rounded, atol=0, rtol=0)
        payload = {'a': a_cpu, 'b': b_cpu, 'reference': reference.cpu(),
                   'candidate': actual.cpu() if isinstance(actual, torch.Tensor) else None,
                   'trusted_clamp': trusted.cpu() if isinstance(trusted, torch.Tensor) else None,
                   'fp64_diagnostic_rounded': fp64_rounded}
        path = data_dir / (case['case_id'] + '.pt')
        torch.save(payload, path)
        records.append({k: v for k, v in case.items() if k not in ('inputs', 'hand_expected')})
        records[-1].update(report, trusted_implementation=trusted_report,
                           fp64_reference_max_abs_error=0.,
                           artifact=str(path.relative_to(output.parent)),
                           artifact_sha256=_sha(path))
    lifecycle = check_lifecycle(candidate, 'cuda')
    errors = controlled_errors('cuda')
    passed = (all(c['status'] == 'provisional_pass' and
                  c['trusted_implementation']['status'] == 'provisional_pass' for c in records)
              and lifecycle['status'] == 'provisional_pass'
              and all(e['detected'] for e in errors))
    result = {
        'spec_version': 'weekly-v2.0', 'task_id': 'OP01', 'numeric_profile': 'F32-v1',
        'status': 'measured_awaiting_joint_confirmation' if passed else 'blocked',
        'tolerance_status': 'provisional', 'formal_evidence': False,
        'tolerance_record': {'version': 'weekly-v2.0-OP01-F32-v1-starting',
                             'atol': ATOL, 'rtol': RTOL, 'threshold_changed': False,
                             'executor': 'Codex assistant', 'joint_confirmation': 'pending'},
        'candidate_id': 'exercises/cuda_ops.cu::add_relu/block256',
        'reference_expression': 'torch.relu(a + b)',
        'trusted_expression': 'torch.clamp(a + b, min=0)',
        'plan_sha256': _sha(plan_path), 'source_sha256': plan['source_sha256'],
        'cases': records, 'lifecycle': lifecycle, 'controlled_errors': errors,
        'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                        'torch': torch.__version__, 'cuda': torch.version.cuda,
                        'device': torch.cuda.get_device_name(), 'precision': settings},
        'elapsed_seconds': time.perf_counter() - started,
        'timing_performed': False, 'model_requests': 0,
        'limitations': ['CUDA development calibration only; DCU requires its own verification.',
                        'No proof for all inputs or all wrong implementations.',
                        'FP64 is an auxiliary diagnostic, not the task reference.',
                        'Pending joint registration; historical timings remain provisional.'],
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--plan', required=True)
    args = parser.parse_args()
    result = calibrate(args.output, args.plan)
    print(json.dumps({'status': result['status'], 'cases': len(result['cases']),
                      'detected_errors': sum(e['detected'] for e in result['controlled_errors']),
                      'tolerance_status': result['tolerance_status']}))
    raise SystemExit(0 if result['status'] != 'blocked' else 1)


if __name__ == '__main__':
    main()
