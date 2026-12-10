"""Deterministic visible precision boundaries, additional to private uniform inputs."""
DEFAULT_PROFILE = 'contract_boundaries_v3'
RESIDUAL_PROFILE = 'residual_rounding_v1'
PROFILES = ('uniform_v1', 'contract_boundaries_v2', DEFAULT_PROFILE, RESIDUAL_PROFILE)


def specs(task, profile):
    if profile not in PROFILES:
        raise ValueError('unknown validation profile')
    if profile == RESIDUAL_PROFILE:
        if task != 'residual_rmsnorm_v1':
            raise ValueError('residual rounding profile requires residual_rmsnorm_v1')
        return [
            {'case_id': case_id + '-' + consumer, 'shape': shape, 'base': 0.25,
             'consumer': consumer, 'residual_fill': fill, 'residual_last': last, 'gamma': gamma}
            for case_id, shape in [('public-D02', [16, 256]), ('public-D07', [7, 1003])]
            for consumer, fill, last, gamma in [('numerator', 0., 2**-13, -0.875),
                                                 ('statistic', 2**-13, 0., -0.5)]
        ]
    if profile not in ('contract_boundaries_v2', DEFAULT_PROFILE) or task != 'layernorm_compat_v1':
        return []
    inputs = [
        ('centered-near-constant-' + str(i), [32, 8192], base)
        for i, base in enumerate([0.99951171875, 0.93798828125, 0.75048828125])
    ]
    if profile == 'contract_boundaries_v3':
        inputs.extend([
            ('centered-public-d07', [7, 1003], 0.75),
            ('centered-public-d08', [129, 4097], 0.75),
        ])
    return [
        {'case_id': name, 'shape': shape, 'base': base, 'tail_delta': -0.03125, 'gamma': 1., 'beta': 0.}
        for name, shape, base in inputs
    ]

def complete(rows,task,profile):
 expected=specs(task,profile)
 try:
  actual=[r['input'] for r in rows]
  if len(actual)!=len(expected) or len({r['case_id'] for r in actual})!=len(actual) or {r['case_id'] for r in actual}!={r['case_id'] for r in expected}:return False
  if task=='residual_rmsnorm_v1' and profile==RESIDUAL_PROFILE and any(r.get('comparison')!={'atol':0.,'rtol':0.} for r in rows):return False
  return all(r['input'] in expected and len(r['checks'])==2 and all(c['status']=='provisional_pass' for c in r['checks']) and r['lifecycle']['status']=='provisional_pass' for r in rows)
 except (KeyError,TypeError):return False

def first_failure(rows):
    residual = {}
    for row in rows:
        bad = next((c for c in row['checks'] if c['status'] != 'provisional_pass'), None)
        if not bad and row['lifecycle']['status'] == 'provisional_pass':
            continue
        spec = row['input']
        if 'consumer' in spec:
            check = bad or row['lifecycle']
            residual.setdefault(spec['consumer'], {'input': spec, 'status': check['status'],
                'phase': 'exact_output' if bad else 'lifecycle',
                'first_violation': check.get('first_violation'), 'reason': check.get('reason'),
                'different_elements': check.get('bad_element_count')})
        else:
            return {'kind': 'visible_precision_boundary', 'input': spec,
                    'first_violation': (bad or {}).get('first_violation'), 'check': bad,
                    'lifecycle': row['lifecycle'], 'candidate_intermediates': 'unknown',
                    'reference_definition': 'original FP32 centered population variance, epsilon/tolerance unchanged'}
    if residual:
        return {'kind': 'public_residual_rounding', 'observations': list(residual.values()),
                'reference_definition': 'Round X + residual to FP16, then use U in both the numerator and the FP32 row square mean. The exact-output probes compare the final FP16 tensor.',
                'candidate_intermediates': 'unknown'}
    return None


def boundary_inputs(spec):
    import torch
    shape = spec['shape']
    x = torch.full(shape, spec['base'], dtype=torch.float16)
    gamma = torch.full((shape[1],), spec['gamma'], dtype=torch.float16)
    if 'consumer' in spec:
        residual = torch.full_like(x, spec['residual_fill'])
        residual[:, -1] = spec['residual_last']
        return x, residual, gamma
    x[:, -1] = spec['base'] + spec['tail_delta']
    return x, gamma, torch.full_like(gamma, spec['beta'])


def run(data, task, task_key, profile):
    import torch
    from runner.device_package import LaunchGraph
    from runner.weekly import check_call, check_lifecycle, tensor_hash

    rows = []
    for spec in specs(task_key, profile):
        item = next((v for v in data['cases'].values() if v['shape'] == spec['shape']), None)
        if item is None:
            raise ValueError('required boundary geometry missing from bound device package')
        graph = LaunchGraph(item['graph'], item['io'])
        cpu = boundary_inputs(spec)
        values = tuple(v.to('cuda') for v in cpu)
        counter = {'calls': 0, 'device_launches': 0}

        def call(*inputs):
            out = torch.full(task.output_shape(inputs), float('nan'), dtype=getattr(torch, task.output_dtype), device=inputs[0].device)
            graph(*inputs, out)
            counter['calls'] += 1
            counter['device_launches'] += len(item['graph']['calls'])
            return out

        exact = 'consumer' in spec
        atol, rtol = (0., 0.) if exact else (task.atol, task.rtol)
        checks = [check_call(task, call, values, atol=atol, rtol=rtol) for _ in range(2)]
        life = check_lifecycle(task, call, values, atol=task.atol, rtol=task.rtol)
        row = {'input': spec, 'input_sha256': tensor_hash(*cpu), 'checks': checks, 'lifecycle': life, 'runtime_cumulative': dict(counter)}
        if exact:
            row['comparison'] = {'atol': atol, 'rtol': rtol}
        rows.append(row)
    return rows
