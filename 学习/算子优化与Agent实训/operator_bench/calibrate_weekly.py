"""One-task-at-a-time OP02--OP08 calibration and CPU evidence verification."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import torch
import torch.nn.functional as F

from . import advanced_f32_check as checks
from . import advanced_f32_reference as refs
from .cuda import ROOT

TASKS = {'OP02': 'reduce_sum', 'OP03': 'softmax_f32', 'OP04': 'rmsnorm_f32',
         'OP05': 'layer_norm', 'OP06': 'matmul_f32', 'OP07': 'matmul_bias_silu',
         'OP08': 'residual_rms_norm'}
TOLERANCES = {'OP02': (1e-3, 1e-5), 'OP03': (1e-5, 1e-5),
              'OP04': (1e-5, 1e-5), 'OP05': (1e-5, 1e-5),
              'OP06': (1e-4, 1e-4), 'OP07': (1e-3, 1e-3), 'OP08': (1e-3, 1e-3)}


def profile(task):
    return 'F16-RND-v1' if task in ('OP07', 'OP08') else 'F32-v1'


def reference(task):
    if task == 'OP02':
        return lambda x: torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)
    return lambda *args: checks._reference(TASKS[task], args)


def cases(task):
    if task == 'OP02':
        from .reduce_split_f32 import cases as reduce_cases
        for cid, seed, x in reduce_cases(): yield cid, seed, (x,)
        yield 'H01-hand', None, (torch.tensor([[1., 2., 3.], [-1., 0., 1.]]),)
    else:
        factory = {'OP03': checks._softmax_cases, 'OP04': checks._rmsnorm_cases,
                   'OP05': checks._layernorm_cases, 'OP06': checks._matmul_cases,
                   'OP07': checks._mbs_cases, 'OP08': checks._rrn_cases}[task]
        for cid, seed, args in factory():
            yield cid, seed, (args,) if isinstance(args, torch.Tensor) else args
        if task == 'OP03':
            yield 'H01-hand', None, (torch.zeros(2, 4),)
        if task == 'OP04':
            yield 'H01-hand', None, (torch.tensor([[3., 4.]]), torch.tensor([2., .5]))
        if task == 'OP05':
            yield 'H01-hand', None, (torch.tensor([[1., 3.], [3., 1.]]),
                                     torch.tensor([2., .5]), torch.tensor([.25, -.25]))
        if task == 'OP07':
            yield 'H03-hand', None, (torch.tensor([[1., 0.]]).half(),
                torch.tensor([[1., -1.], [0., 0.]]).half(), torch.zeros(2).half())
        if task == 'OP08':
            yield 'H02-hand', None, (torch.ones(1, 2).half(), torch.zeros(1, 2).half(),
                                     torch.tensor([1., 2.]).half())


def analytic_expected(task, cid):
    if cid not in ('H01-hand', 'H03-hand', 'H02-hand'): return None
    if task == 'OP02': return torch.tensor([[6.], [0.]])
    if task == 'OP03': return torch.full((2, 4), .25)
    if task == 'OP04': return torch.tensor([[6 / math.sqrt(12.5 + 1e-5), 2 / math.sqrt(12.5 + 1e-5)]])
    if task == 'OP05':
        s = math.sqrt(1 + 1e-5)
        return torch.tensor([[-2 / s + .25, .5 / s - .25], [2 / s + .25, -.5 / s - .25]])
    if task == 'OP06': return torch.tensor([[4., 5.], [10., 11.]])
    if task == 'OP07': return torch.tensor([[1 / (1 + math.exp(-1)), -1 / (1 + math.exp(1))]]).half()
    if task == 'OP08': return torch.tensor([[1., 2.]]).half()


def trusted(task):
    if task == 'OP02':
        return lambda x: torch.stack([part.sum(-1) for part in x.chunk(2, -1)], -1).sum(-1, keepdim=True)
    if task == 'OP03':
        def softmax(x):
            e = torch.exp(x - x.amax(-1, keepdim=True))
            return e / e.sum(-1, keepdim=True)
        return softmax
    if task == 'OP04': return lambda x, g: F.rms_norm(x, (x.shape[-1],), g, eps=1e-5)
    if task == 'OP05':
        return lambda x, g, b: (x - x.mean(-1, keepdim=True)) * torch.rsqrt(
            x.var(-1, correction=0, keepdim=True) + 1e-5) * g + b
    if task == 'OP06': return lambda a, b: (a[:, :, None] * b[None, :, :]).sum(1)
    if task == 'OP07':
        return lambda a, b, bias: F.silu(((a.float() @ b.float()).half().float() + bias.float()).half().float()).half()
    return lambda x, r, g: F.rms_norm((x.float() + r.float()).half().float(),
                                     (x.shape[-1],), g.float(), eps=1e-5).half()


def auxiliary(task, args):
    a = tuple(x.double() for x in args)
    if task == 'OP02': y = a[0].sum(-1, keepdim=True)
    elif task == 'OP03': y = torch.softmax(a[0], -1)
    elif task == 'OP04': y = a[0] * torch.rsqrt(a[0].square().mean(-1, keepdim=True) + 1e-5) * a[1]
    elif task == 'OP05': y = F.layer_norm(a[0], (a[0].shape[-1],), a[1], a[2], eps=1e-5)
    elif task == 'OP06': y = a[0] @ a[1]
    elif task == 'OP07':
        c = (a[0] @ a[1]).half()
        d = (c.double() + a[2]).half().double()
        y = d * torch.sigmoid(d)
    else:
        u = (a[0] + a[1]).half().double()
        y = u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-5) * a[2]
    return y.to(torch.float16 if profile(task) == 'F16-RND-v1' else torch.float32)


def measure(actual, expected, tol):
    if not torch.isfinite(expected).all().item():
        return {'status': 'reference_error', 'reason': 'nonfinite reference'}
    if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
            or actual.dtype != expected.dtype or actual.device != expected.device
            or not actual.is_contiguous()):
        return {'status': 'interface_fail', 'reason': 'output shape/dtype/device/contiguity'}
    if not torch.isfinite(actual).all().item():
        return {'status': 'numeric_fail', 'reason': 'nonfinite output'}
    error = (actual.double() - expected.double()).abs()
    allowed = tol[0] + tol[1] * expected.double().abs()
    index = int(error.argmax().item())
    position, rest = [], index
    for length in reversed(expected.shape):
        position.insert(0, rest % length); rest //= length
    ratio = torch.where(allowed > 0, error / allowed,
                        torch.where(error == 0, 0., float('inf')))
    result = {'status': 'provisional_pass', 'max_abs_error': error.max().item(),
              'over_threshold_count': int((error > allowed).sum().item()),
              'worst_position': position, 'expected': expected.flatten()[index].item(),
              'actual': actual.flatten()[index].item(),
              'allowed_at_worst': allowed.flatten()[index].item(),
              'max_error_to_allowed_ratio': None if torch.isinf(ratio).any().item() else ratio.max().item()}
    try:
        torch.testing.assert_close(actual, expected, atol=tol[0], rtol=tol[1],
                                   equal_nan=False, check_dtype=True, check_device=True)
        if result['over_threshold_count']: result['status'] = 'numeric_fail'
    except AssertionError: result['status'] = 'numeric_fail'
    return result


def _equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _invoke(fn, ref, args, tol):
    before = tuple(t.clone() for t in args)
    expected = ref(*(t.clone() for t in before))
    if not torch.isfinite(expected).all().item():
        return {'status': 'reference_error'}, None, expected
    try:
        y = fn(*args)
        if args[0].device.type == 'cuda': torch.cuda.synchronize()
    except Exception as error: return {'status': 'runtime_fail', 'reason': str(error)}, None, expected
    result = measure(y, expected, tol)
    result['input_bytewise_unchanged'] = all(_equal(a, b) for a, b in zip(args, before))
    if not result['input_bytewise_unchanged']:
        result.update(status='interface_fail', reason='input bytes modified')
    if isinstance(y, torch.Tensor) and any(
            y.untyped_storage().data_ptr() == x.untyped_storage().data_ptr() for x in args):
        result.update(status='interface_fail', reason='output aliases input')
    return result, y, expected


def validate_call(fn, ref, args, tol):
    return _invoke(fn, ref, tuple(t.clone() for t in args), tol)


def lifecycle(fn, ref, cpu_args, tol, device='cpu', evidence=None):
    args = tuple(t.to(device).clone() for t in cpu_args)
    first_report, first, _ = _invoke(fn, ref, args, tol)
    if first_report['status'] != 'provisional_pass': return first_report
    saved = first.clone(); addresses = [t.data_ptr() for t in args]
    for t in args: t.flatten()[0].add_(.5)
    second, second_y, second_ref = _invoke(fn, ref, args, tol)
    if not _equal(first, saved): second.update(status='interface_fail', reason='retained output overwritten')
    second['same_input_addresses'] = addresses == [t.data_ptr() for t in args]
    if evidence is not None:
        evidence.update(first_output=saved.cpu(), retained_output=first.cpu(),
                        second_output=second_y.cpu() if second_y is not None else None,
                        second_reference=second_ref.cpu(),
                        updated_inputs=tuple(t.cpu() for t in args))
    return second


def semantic_errors(task):
    if task == 'OP02':
        return [('omit_tail', lambda x: x[:, :-1].sum(-1, keepdim=True), 'R06-tail'),
                ('wrong_axis', lambda x: x.sum(0, keepdim=True), 'R01-random-2026'),
                ('mean_instead_of_sum', lambda x: x.mean(-1, keepdim=True), 'R01-ones')]
    if task == 'OP03':
        return [('wrong_axis', lambda x: torch.softmax(x, 0), 'R01-random-2026'),
                ('no_stabilization', lambda x: x.exp() / x.exp().sum(-1, keepdim=True), 'R02-row_shift-2026')]
    if task == 'OP04':
        return [('omit_gamma', lambda x, g: refs.ref_rmsnorm_f32(x, torch.ones_like(g)), 'R01-gamma_nonuniform-2026'),
                ('wrong_epsilon', lambda x, g: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + .1) * g, 'R02-near_zero')]
    if task == 'OP05':
        return [('omit_beta', lambda x, g, b: refs.ref_layer_norm(x, g, torch.zeros_like(b)), 'R02-constant'),
                ('omit_gamma', lambda x, g, b: refs.ref_layer_norm(x, torch.ones_like(g), b), 'R02-random-2026'),
                ('sample_variance', lambda x, g, b: (x-x.mean(-1, keepdim=True)) * torch.rsqrt(x.var(-1, correction=1, keepdim=True)+1e-5)*g+b, 'R02-row_difference-2026')]
    if task == 'OP06':
        return [('omit_last_k', lambda a, b: a[:, :-1] @ b[:-1, :], 'H01-hand'),
                ('mean_instead_of_sum', lambda a, b: (a @ b) / a.shape[1], 'H01-hand')]
    if task == 'OP07':
        return [('omit_bias', lambda a, b, bias: refs.ref_matmul_bias_silu(a,b,torch.zeros_like(bias)), 'G02-zero_A'),
                ('omit_silu', lambda a,b,bias: ((a.float()@b.float()).half().float()+bias.float()).half(), 'H03-hand')]
    return [('omit_residual', lambda x,r,g: refs.ref_residual_rms_norm(x,torch.zeros_like(r),g), 'R02-nonzero_residual-2026'),
            ('omit_gamma', lambda x,r,g: refs.ref_residual_rms_norm(x,r,torch.ones_like(g)), 'R02-random-2026')]


def rounding_errors(task, device='cpu'):
    if task not in ('OP07', 'OP08'): return []
    lookup = {cid: args for cid, _, args in cases(task)}
    results = []
    names = ('omit_C_round', 'omit_D_round') if task == 'OP07' else ('omit_U_round',)
    for name in names:
        cid = 'H02-round_D' if name == 'omit_D_round' else 'H01-round_C' if task == 'OP07' else 'H01-round_U'
        args = tuple(t.to(device) for t in lookup[cid])
        if task == 'OP07':
            a, b, bias = args
            p = a.float() @ b.float()
            c = p if name == 'omit_C_round' else p.half()
            d = c.float() + bias.float()
            if name != 'omit_D_round': d = d.half()
            y = (d.float() * torch.sigmoid(d.float())).half()
            expected_stages = refs.ref_matmul_bias_silu_stages(*args)
            actual_stage = c if name == 'omit_C_round' else d
            expected_stage = expected_stages[0 if name == 'omit_C_round' else 1]
        else:
            x, r, g = args
            actual_stage = x.float() + r.float()
            y = (actual_stage * torch.rsqrt(actual_stage.square().mean(-1, keepdim=True) + 1e-5) * g.float()).half()
            expected_stage = refs.ref_residual_rms_norm_stages(*args)[0]
        expected = reference(task)(*args)
        stage = measure(actual_stage, expected_stage, (0., 0.))
        raw_error = (actual_stage.double() - expected_stage.double()).abs().max().item()
        report = {'mutant': name, 'case_id': cid, 'final_y': measure(y, expected, TOLERANCES[task]),
                  'stage_check': stage, 'raw_intermediate_max_abs_error': raw_error,
                  'path_detected': stage['status'] != 'provisional_pass' and raw_error > 0}
        results.append((report, {'args': tuple(t.cpu() for t in args), 'actual': y.cpu(),
                                'reference': expected.cpu(), 'actual_stage': actual_stage.cpu(),
                                'expected_stage': expected_stage.cpu()}))
    return results


def variant_ids(task):
    if task == 'OP02': return ('split1', 'split2', 'split4')
    if task == 'OP03': return ('baseline', 'warp')
    if task == 'OP06': return checks.MATMUL_TASKS
    return (TASKS[task],)


def functions(task):
    if task == 'OP02':
        from .reduce_split_f32 import function
        return {name: function(int(name[-1])) for name in variant_ids(task)}
    if task == 'OP03':
        from .softmax_warp_f32 import function
        return {name: function(name) for name in variant_ids(task)}
    module = checks.load_advanced_f32_cuda('exercises')
    return {name: (lambda *args, entry=name: getattr(module, entry)(*args, 256))
            for name in variant_ids(task)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists(): raise FileExistsError(str(path))
    torch.save(data, path)
    return {'artifact': name, 'artifact_sha256': sha(path)}


def _check_plan(plan_path, task):
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for name, digest in plan['source_sha256'].items():
        if sha(ROOT / name) != digest: raise ValueError('Source changed: ' + name)
    if plan['tasks'][task]['tolerance'] != list(TOLERANCES[task]):
        raise ValueError('Tolerance mismatch')
    return plan


@torch.inference_mode()
def run(task, plan_path, output):
    plan_path, output = Path(plan_path), Path(output)
    if output.exists() or output.parent.exists():
        raise FileExistsError('Use a new observation directory; refusing overwrite')
    plan = _check_plan(plan_path, task)
    output.parent.mkdir(parents=True)
    started = time.perf_counter()
    precision = refs.configure_cuda_precision()
    variants = functions(task)
    ref, tol = reference(task), TOLERANCES[task]
    records = []
    cpu_cases = list(cases(task))
    assert [c[0] for c in cpu_cases] == plan['tasks'][task]['case_ids']
    assert list(variants) == plan['tasks'][task]['variants']
    for cid, seed, cpu_args in cpu_cases:
        args = tuple(t.to('cuda') for t in cpu_args)
        expected = ref(*(t.clone() for t in args))
        hand = analytic_expected(task, cid)
        if hand is not None:
            torch.testing.assert_close(expected.cpu(), hand, atol=tol[0], rtol=tol[1],
                                       check_dtype=True, check_device=True, equal_nan=False)
        candidate_records, outputs = {}, {}
        for name, fn in variants.items():
            r, y, _ = validate_call(fn, ref, args, tol)
            candidate_records[name] = r
            outputs[name] = y.cpu() if isinstance(y, torch.Tensor) else None
        trusted_report, trusted_y, _ = validate_call(trusted(task), ref, args, tol)
        hp = auxiliary(task, cpu_args)
        stage_records, stage_outputs, expected_stages = [], [], []
        if task in ('OP07', 'OP08'):
            module = checks.load_advanced_f32_cuda('exercises')
            stage_args = tuple(t.clone() for t in args)
            before = tuple(t.clone() for t in stage_args)
            stages = getattr(module, TASKS[task] + '_stages')(*stage_args, 256)
            torch.cuda.synchronize()
            expected_s = getattr(refs, 'ref_' + TASKS[task] + '_stages')(*(t.clone() for t in args))
            names = ('C', 'D', 'Y') if task == 'OP07' else ('U', 'Y')
            for name, actual, target in zip(names, stages, expected_s):
                stage_tol = (0., 0.) if cid.startswith('H') and name != 'Y' else tol
                record = measure(actual, target, stage_tol)
                record.update(stage=name, atol=stage_tol[0], rtol=stage_tol[1],
                              input_bytewise_unchanged=all(_equal(a,b) for a,b in zip(stage_args,before)))
                if not record['input_bytewise_unchanged']: record['status'] = 'interface_fail'
                stage_records.append(record);stage_outputs.append(actual.cpu());expected_stages.append(target.cpu())
            # Exact probes pin the specified rounding chain to hand-known C/D/U.
            if cid == 'H01-round_C':
                assert torch.equal(expected_s[0].cpu(), torch.ones(1,1).half())
                assert torch.equal(expected_s[1].cpu(), torch.zeros(1,1).half())
            if cid == 'H02-round_D':
                for v in expected_s[:2]: assert torch.equal(v.cpu(), torch.tensor([[1.,2048.]]).half())
            if cid == 'H01-round_U': assert torch.equal(expected_s[0].cpu(), cpu_args[0])
        artifact = _save(output.parent, 'cases/' + cid + '.pt', {
            'inputs': cpu_args, 'reference': expected.cpu(), 'outputs': outputs,
            'trusted': trusted_y.cpu() if isinstance(trusted_y, torch.Tensor) else None,
            'auxiliary': hp, 'candidate_stages': stage_outputs, 'reference_stages': expected_stages})
        records.append({'case_id': cid, 'seed': seed, 'shapes': [list(t.shape) for t in cpu_args],
                        'candidates': candidate_records, 'trusted': trusted_report,
                        'auxiliary_diagnostic': measure(hp, expected.cpu(), tol),
                        'stages': stage_records, 'analytic_reference_checked': hand is not None, **artifact})
    lifecycle_records = {}
    for name, fn in variants.items():
        raw = {}
        result = lifecycle(fn, ref, cpu_cases[0][2], tol, 'cuda', raw)
        lifecycle_records[name] = {**result, **_save(output.parent, 'lifecycle/' + name + '.pt', raw)}
    lookup = {cid: args for cid, _, args in cpu_cases}
    witness = cpu_cases[0][0]
    def modify(*args):
        y = ref(*args);args[0].flatten()[0].add_(1.);return y
    common = [('wrong_dtype', lambda *a: ref(*a).float() if profile(task)=='F16-RND-v1' else ref(*a).half(), witness),
              ('wrong_shape', lambda *a: ref(*a).flatten(), witness),
              ('nonfinite_output', lambda *a: torch.full_like(ref(*a),float('nan')), witness),
              ('modify_input', modify, witness),
              ('zero_output', lambda *a: torch.zeros_like(ref(*a)), witness)]
    errors = []
    for name, fn, cid in common + semantic_errors(task):
        args = tuple(t.to('cuda') for t in lookup[cid])
        r, actual, expected = validate_call(fn, ref, args, tol)
        raw = {'inputs': lookup[cid], 'actual': actual.cpu() if isinstance(actual,torch.Tensor) else None,
               'reference': expected.cpu()}
        errors.append({'mutant': name, 'case_id': cid, **r,
                       'detected': r['status'] in ('numeric_fail','interface_fail'),
                       **_save(output.parent, 'errors/'+name+'.pt', raw)})
    for name in ('stale_output','overwrite_output'):
        cache = []
        def cached(*args):
            y = ref(*args)
            if not cache: cache.append(y)
            elif name == 'overwrite_output': cache[0].copy_(y)
            return cache[0]
        raw = {};r = lifecycle(cached, ref, cpu_cases[0][2], tol, 'cuda', raw)
        errors.append({'mutant':name, 'case_id':witness, **r,
                       'detected':r['status'] in ('numeric_fail','interface_fail'),
                       **_save(output.parent,'errors/'+name+'.pt',raw)})
    rounding = []
    for r, raw in rounding_errors(task, 'cuda'):
        rounding.append({**r, **_save(output.parent,'errors/'+r['mutant']+'.pt',raw)})
    good = all(r['trusted']['status']=='provisional_pass' and
               all(x['status']=='provisional_pass' for x in r['candidates'].values()) and
               all(x['status']=='provisional_pass' for x in r['stages']) for r in records)
    good = good and all(x['status']=='provisional_pass' for x in lifecycle_records.values())
    good = good and all(e['detected'] for e in errors) and all(e['path_detected'] for e in rounding)
    result = {'task_id':task,'numeric_profile':profile(task),'spec_version':'weekly-v2.0',
        'run_id':task.lower()+'-cuda-calibration-20261126',
        'status':'measured_awaiting_joint_confirmation' if good else 'blocked',
        'tolerance_status':'provisional','formal_evidence':False,
        'tolerance_record':{'atol':tol[0],'rtol':tol[1],'version':'weekly-v2.0-'+task+'-'+profile(task)+'-starting',
                            'threshold_changed':False,'executor':'Codex assistant','joint_confirmation':'pending'},
        'plan_sha256':sha(plan_path),'source_sha256':plan['source_sha256'],
        'cases':records,'lifecycle':lifecycle_records,'controlled_errors':errors,'rounding_errors':rounding,
        'variants':list(variants),'precision_settings':precision,
        'environment':{'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(),
                       'python':platform.python_version(),'platform':platform.platform()},
        'elapsed_seconds':time.perf_counter()-started,'timing_performed':False,'model_requests':0,
        'limitations':['CUDA development evidence; DCU is not relabeled.',
                      'FP64 auxiliary preserves half rounding but is not the task reference.',
                      'No proof for all inputs or all possible faults; joint confirmation pending.']}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def verify(output):
    output = Path(output);root = output.parent
    report = json.loads(output.read_text(encoding='utf-8'));task = report['task_id'];tol = TOLERANCES[task]
    plan_path = root.parent/'remaining-plan.json'
    assert sha(plan_path)==report['plan_sha256']
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    for name,digest in plan['source_sha256'].items():
        assert sha(root.parent/'sources-weekly'/name)==digest,name
    assert report['source_sha256']==plan['source_sha256']
    assert (report['tolerance_record']['atol'],report['tolerance_record']['rtol'])==tol
    assert report['tolerance_status']=='provisional' and not report['formal_evidence']
    assert report['tolerance_record']['joint_confirmation']=='pending'
    assert not report['tolerance_record']['threshold_changed']
    assert not report['timing_performed'] and report['model_requests']==0
    originals={cid:args for cid,_,args in cases(task)}
    assert [r['case_id'] for r in report['cases']]==plan['tasks'][task]['case_ids']
    max_errors={v:0. for v in report['variants']}
    def load(record):
        p=root/record['artifact'];assert sha(p)==record['artifact_sha256']
        return torch.load(p,map_location='cpu',weights_only=True)
    def metric_equal(saved,actual,expected,tolerance):
        computed=measure(actual,expected,tolerance)
        for k,v in computed.items(): assert saved[k]==v,(task,k,saved[k],v)
    for case in report['cases']:
        raw=load(case)
        assert len(raw['inputs'])==len(originals[case['case_id']])
        assert all(_equal(a,b) for a,b in zip(raw['inputs'],originals[case['case_id']]))
        hand=analytic_expected(task,case['case_id'])
        if hand is not None:torch.testing.assert_close(raw['reference'],hand,atol=tol[0],rtol=tol[1])
        for name,record in case['candidates'].items():
            metric_equal(record,raw['outputs'][name],raw['reference'],tol)
            assert record['input_bytewise_unchanged']
            max_errors[name]=max(max_errors[name],record.get('max_abs_error',0.))
        metric_equal(case['trusted'],raw['trusted'],raw['reference'],tol)
        metric_equal(case['auxiliary_diagnostic'],raw['auxiliary'],raw['reference'],tol)
        torch.testing.assert_close(raw['auxiliary'],auxiliary(task,raw['inputs']),atol=0,rtol=0)
        for i,s in enumerate(case['stages']):
            metric_equal(s,raw['candidate_stages'][i],raw['reference_stages'][i],(s['atol'],s['rtol']))
    for name,r in report['lifecycle'].items():
        raw=load(r);assert r['same_input_addresses']
        assert _equal(raw['first_output'],raw['retained_output'])
        metric_equal(r,raw['second_output'],raw['second_reference'],tol)
    for r in report['controlled_errors']:
        raw=load(r);assert r['detected'] and r['status'] in ('numeric_fail','interface_fail')
        if r['mutant'] not in ('stale_output','overwrite_output','modify_input'):
            metric_equal(r,raw['actual'],raw['reference'],tol)
        if r['mutant']=='overwrite_output':assert not _equal(raw['first_output'],raw['retained_output'])
        if r['mutant']=='stale_output':assert measure(raw['second_output'],raw['second_reference'],tol)['status']=='numeric_fail'
    for r in report['rounding_errors']:
        raw=load(r);metric_equal(r['final_y'],raw['actual'],raw['reference'],tol)
        metric_equal(r['stage_check'],raw['actual_stage'],raw['expected_stage'],(0.,0.))
        assert r['path_detected'] and r['raw_intermediate_max_abs_error']==(
            raw['actual_stage'].double()-raw['expected_stage'].double()).abs().max().item()>0
    return {'task_id':task,'verified':True,'status':report['status'],'cases':len(report['cases']),
            'variants':len(report['variants']),'max_abs_error_by_variant':max_errors,
            'controlled_errors':len(report['controlled_errors']),'rounding_errors':len(report['rounding_errors'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    execute=commands.add_parser('run');execute.add_argument('--task',choices=TASKS,required=True)
    execute.add_argument('--plan',required=True);execute.add_argument('--output',required=True)
    check=commands.add_parser('verify');check.add_argument('output')
    args=parser.parse_args()
    if args.command=='verify':print(json.dumps(verify(args.output)));return
    report=run(args.task,args.plan,args.output)
    print(json.dumps({'task_id':args.task,'status':report['status'],'cases':len(report['cases']),
                      'variants':len(report['variants']),'controlled_errors':len(report['controlled_errors']),
                      'rounding_errors':len(report['rounding_errors'])}))
    raise SystemExit(0 if report['status']!='blocked' else 1)


if __name__=='__main__':main()
