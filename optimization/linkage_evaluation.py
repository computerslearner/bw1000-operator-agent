"""Public full-shape replay of frozen K7 -> handoff02 model optimization.

No model requests, kernel edits, production dispatch changes or private datasets.
Run freeze before run; completed observations are immutable and resumable.
Summarize needs only Python's standard library and the downloaded observation.
"""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'results/engineering/operator_skills/handoff02_effects01'
PAIRS = {'parent_final': ('parent', 'final'), 'torch_parent': ('torch', 'parent'),
         'torch_final': ('torch', 'final'), 'old_final': ('old', 'final')}


class AdmissionUnavailable(RuntimeError):
    """No kernel was attempted; preserve receipts and allow the same run to resume."""


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def freeze(path, value):
    if Path(path).exists():
        if read(path) != value:
            raise ValueError('frozen observation changed: ' + str(path))
    else:
        save(path, value)


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def checked(record):
    if sha(record['path']) != record['sha256']:
        raise ValueError('evidence changed: ' + record['path'])
    return Path(record['path'])


def geometric(values):
    if not values or any(v is None or not math.isfinite(v) or v <= 0 for v in values):
        return None
    return math.exp(statistics.mean(map(math.log, values)))


def verdict(ratios, gains, stable, *, identical=False):
    if identical:
        return 'identity_1.0'
    if len(ratios) != 3 or not all(stable) or any(v is None for v in ratios):
        return 'unconfirmed'
    if all(r > 1 + g for r, g in zip(ratios, gains)):
        return 'win'
    if all(r < 1 / (1 + g) for r, g in zip(ratios, gains)):
        return 'loss'
    if all(1 / (1 + g) <= r <= 1 + g for r, g in zip(ratios, gains)):
        return 'tie'
    return 'mixed'


def source_identity(task, cid, contract, out):
    from optimization.candidates import CandidateStore
    c = CandidateStore().load(cid, task_key=task, task_hash=contract['task_hash'])
    # Preserve only the exact source bundle required by this public comparison.
    target = out / 'sources' / cid
    c.materialize(target) if not target.exists() else None
    for name, data in c.files.items():
        if (target / 'source' / name).read_bytes() != data:
            raise ValueError('saved source differs')
    return {'candidate': cid, 'manifest': c.manifest_sha256, 'files': c.manifest['files'],
            'entry': c.manifest['entry'], 'parent': c.manifest['parent_id'],
            'plan': {'block': 256, 'threads': 128}, 'snapshot': str(target)}


def verify_model_chain(task, parent_id, final_id, campaign, out):
    from agent.advisor import Advisor
    from agent.source_workflow import proposal_patch
    from optimization.candidates import CandidateStore
    store = CandidateStore()
    chain = []
    cid = final_id
    while cid != parent_id:
        child = store.load(cid)
        item = campaign['candidates'][cid]
        folder = Path(item['introduced_by'])
        receipt = read(folder / 'request-state.json')
        checked({'path': str(folder / 'request.json'), 'sha256': receipt['request_sha256']})
        checked({'path': str(folder / 'response.json'), 'sha256': receipt['response_sha256']})
        model = read(checked(campaign['spec']['config']))['model']
        decision, _ = Advisor(model).parse_response((folder / 'response.json').read_bytes(),
                                                    (folder / 'request.json').stat().st_size)
        parent = store.load(child.manifest['parent_id'])
        if decision['parent_id'] != parent.id:
            raise ValueError('model parent mismatch')
        proposal = {k: decision.get(k) for k in ('reason', 'hypothesis', 'evidence_ids',
                    'expected_observation', 'falsification', 'edits')}
        patch = proposal_patch({**proposal, 'action': 'patch'}, parent.files,
                    set(decision['evidence_ids']), allow_patch=True, explain_matches=True,
                    infer_line_endings=campaign.get('feedback_version', 1) >= 3)
        if patch != child.diff or patch != (folder / 'proposal.diff').read_bytes():
            raise ValueError('model patch does not reproduce stored diff')
        evidence = out / 'provenance' / task / cid
        evidence.mkdir(parents=True, exist_ok=True)
        for name in ('response.json', 'request-state.json', 'proposal.diff'):
            data = (folder / name).read_bytes()
            dest = evidence / name
            if dest.exists() and dest.read_bytes() != data:
                raise ValueError('provenance snapshot changed')
            if not dest.exists():
                dest.write_bytes(data)
        chain.append({'child': cid, 'parent': parent.id, 'model_patch_reproduced': True,
                      'request': ref(folder / 'request.json'), 'response': ref(folder / 'response.json'),
                      'receipt': ref(folder / 'request-state.json'), 'patch': ref(folder / 'proposal.diff')})
        cid = parent.id
        if len(chain) > 8:
            raise ValueError('unexpected lineage length')
    return chain


def register(out, image=None):
    from runner.task_registry import get_task_adapter
    from runner.device_pool import MASKS, scan, choose
    from optimization.isolation import IMAGE
    image = IMAGE if image is None else image
    subprocess.run(['docker', 'image', 'inspect', image], check=True, capture_output=True, timeout=30)
    handoff = ROOT / 'results/engineering/operator_skills/handoff02'
    old = ROOT / 'results/engineering/operator_skills/v6_evaluation01'
    p, h, audit = (read(handoff / n) for n in ('protocol.json', 'handoff.json', 'audit.json'))
    submission = read(old / 'submission.json')
    if h['status'] != 'complete_public_development_handoff':
        raise ValueError('handoff is incomplete')
    mapping = read(ROOT / 'env/device_mapping.json')['devices']
    env = os.environ.copy()
    for name in MASKS:
        env.pop(name, None)
    live = subprocess.run([sys.executable, '-m', 'runner.device_pool', '--enumerate'], env=env,
                           check=True, capture_output=True, text=True, timeout=30)
    if json.loads(live.stdout) != mapping:
        raise ValueError('HIP inventory changed')
    if (out / 'device-selection.json').exists():
        selected = read(out / 'device-selection.json')['selected']
    else:
        rows = scan(mapping)
        preferred = [r if r['pci_bus_id'] == '0000:b8:00.0' else {**r, 'samples': []} for r in rows]
        try:
            selected = choose(preferred, min_free_bytes=8 * 2**30, max_busy=10)
        except RuntimeError:
            selected = choose(rows, min_free_bytes=8 * 2**30, max_busy=10)
        freeze(out / 'device-selection.json', {'selected': selected, 'mapping': mapping, 'observations': rows,
              'policy': {'max_busy': 10, 'min_free_bytes': 8 * 2**30, 'prefer_pci': '0000:b8:00.0'}})
    tasks = {}
    for task, original in p['tasks'].items():
        adapter = get_task_adapter(task)
        contract = adapter.contract_descriptor()
        if contract != original['contract']:
            raise ValueError('contract changed: ' + task)
        for item in original['contract_files'].values():
            checked(item)
        shapes = read(adapter.task.directory / 'cases.json')['shapes']
        if shapes != original['all_shapes'] or len(shapes) != 8:
            raise ValueError('public shape registry changed')
        for item in original['export']['files'].values():
            checked(item)
        for step in original['original']['rebuild']['chain']:
            for field in ('request', 'response', 'receipt'):
                checked(step[field])
        v = h['tasks'][task]
        identities = {role: source_identity(task, cid, contract, out) for role, cid in
                      {'parent': original['candidate'], 'final': v['accepted'],
                       'old': submission['contracts'][task]['candidate']}.items()}
        if identities['parent']['manifest'] != original['manifest']:
            raise ValueError('K7 manifest mismatch')
        if identities['parent']['files'] != {n: x['sha256'] for n, x in original['export']['files'].items()}:
            raise ValueError('K7 export bytes mismatch')
        old_contract = submission['contracts'][task]
        if any(identities['old'][key] != old_contract[key] for key in ('candidate', 'manifest', 'files')):
            raise ValueError('old frozen submission mismatch')
        # Verify the original frozen submitted copy too, without touching evaluator data.
        from optimization.candidates import load_manifest, read_tree
        snapshot = old / 'submitted-sources' / identities['old']['candidate']
        manifest, digest = load_manifest(snapshot)
        files = read_tree(snapshot / 'source')
        if digest != identities['old']['manifest'] or {n: hashlib.sha256(b).hexdigest() for n, b in files.items()} != manifest['files']:
            raise ValueError('frozen submitted source bytes changed')
        identities['old']['submission_snapshot_patch_present'] = (snapshot / 'change.diff').is_file()
        lineage, costs, evidence = [], None, {}
        if v.get('trajectory'):
            trajectory = read(checked(v['trajectory']))
            campaign = read(checked(trajectory['state']))
            independent = read(checked(v['independent']))
            if independent['accepted'] != v['accepted']:
                raise ValueError('independent adoption mismatch')
            lineage = verify_model_chain(task, original['candidate'], v['accepted'], campaign, out)
            costs = next(row for row in audit['rows'] if row['cell']['id'] == trajectory['cell']['id'])
            evidence = {'trajectory': v['trajectory'], 'independent': v['independent'],
                        'original_packages': independent['packages']}
            for package in independent['packages']:
                checked(package)
            for item in v['exported']['source_files'].values():
                checked(item)
        else:
            prior = read(checked(v['previous']))
            if prior['decision']['selected_candidate'] != v['accepted']:
                raise ValueError('Residual reuse mismatch')
            evidence = {'reused_handoff': v['previous']}
            costs = prior['costs']
        for role in ('parent', 'final', 'old'):
            source = identities[role]
            source['same_as'] = [r for r, x in identities.items()
                                 if r != role and x['files'] == source['files']]
        tasks[task] = {'contract': contract, 'contract_files': original['contract_files'],
            'shapes': shapes, 'target': original['target']['shape_id'],
            'regression': original['regression']['shape_id'], 'roles': identities,
            'historical_decision': v['decision'], 'model_chain': lineage,
            'adoption_evidence': evidence, 'historical_trajectory_cost': costs,
            'generator_provenance': original['original']['rebuild']}
    probe = old / 'rounding_probe.py'
    target = out / 'support/rounding_probe.py'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != probe.read_bytes():
        raise ValueError('public probe changed')
    target.write_bytes(probe.read_bytes())
    frozen_files = [ROOT / n for n in ('optimization/linkage_evaluation.py',
        'optimization/prepared_source.py', 'optimization/device_worker.py',
        'runner/device_export.py' if (ROOT / 'runner/device_export.py').exists() else 'optimization/device_export.py',
        'runner/device_package.py', 'runner/timing.py', 'optimization/native_baselines.py',
        'optimization/library_baselines.py', 'runner/weekly.py')]
    spec = {'version': 'handoff02-public-effects01', 'frozen_unix': time.time(),
        'scope': 'public D01-D08 development replay; no unseen/final-test generalization claim',
        'handoff': ref(handoff / 'handoff.json'), 'handoff_protocol': ref(handoff / 'protocol.json'),
        'historical_audit': ref(handoff / 'audit.json'), 'old_submission': ref(old / 'submission.json'),
        'historical_all_feedback_cost': audit['cost'],
        'generation_stage_cost': read(ROOT / 'results/engineering/p2/generation_release/summary.json')['stage_model_cost'],
        'tasks': tasks, 'device_selection': ref(out / 'device-selection.json'),
        'pci': selected['pci_bus_id'], 'cpu': 16, 'source_files': [ref(f) for f in frozen_files],
        'runtime_image': image, 'runtime_override': 'process-local to this public observation; production unchanged',
        'rounding_probe': ref(target), 'entry': 'optimization.prepared_source.prepare',
        'plan': {'block': 256, 'threads': 128}, 'processes_per_shape': 3,
        'input': {'performance_pattern': 'uniform', 'performance_seed': 2026,
                  'correctness_seeds': [2026, 2027], 'specials': ['zeros', 'tail_probe'],
                  'lifecycle': 'same prepared callable, in-place value update, old output retained'},
        'comparisons': PAIRS, 'primary': 'wall_group_mean_us',
        'timer': 'weekly-v2.0-event-wall-3r-50e-5x50w-seed17',
        'controls': 'two A/A per distinct callable before any cross-arm comparison; gain=max(3%,3*d), max across both arms',
        'admission': 'same PCI, five samples <=10% busy and >=8GiB free; at most 30 readiness scans separated by 2s; abort batch without labeling kernel failure if unavailable',
        'noise': {'iqr_limit': .1, 'aa_drift_limit': .1, 'three_process_ratio_spread_limit': .1,
                  'stability_rechecks': 1},
        'failures': 'correctness failure suppresses that arm/shape performance; missing shape means full GM=null; no retuning; at most two platform attempts; one whole three-process stability recheck if unstable; both windows retained',
        'identity': 'identical source, plan and package graph => incremental ratio exactly 1.0; do not count noise as gain',
        'shape_labels': 'D07 target, D05 regression; D01-D04/D06/D08 other registered development shapes, not unseen samples',
        'library': 'NATIVE for six tasks; contract reference for Residual; staged FP32 GEMM, FP16 C and D, FP32 SiLU for MBS',
        'cost': 'historical generation, selected F3/reused Residual, full 128-request feedback study, new compile/check/timing and elapsed wall separate; this run zero model requests',
        'private_inputs_accessed': False, 'production_changes': False, 'mentor_signed': False}
    freeze(out / 'protocol.json', spec)
    print('FROZEN', sha(out / 'protocol.json'), selected['pci_bus_id'], flush=True)


@contextmanager
def admit(out, label):
    from runner.device_pool import scan, choose
    from optimization.jobs import device_slot
    selection = read(out / 'device-selection.json')
    pci = selection['selected']['pci_bus_id']
    lock = ROOT / 'results/source_optimization' / ('.card-' + pci.replace(':', '_') + '.lock')
    with device_slot(lock, wait_seconds=900) as fd:
        for turn in range(30):
            rows = scan(selection['mapping'])
            save(out / 'admission' / (label + '-' + str(time.time_ns()) + '.json'), rows)
            try:
                choose([r if r['pci_bus_id'] == pci else {**r, 'samples': []} for r in rows],
                       min_free_bytes=8 * 2**30, max_busy=10)
            except RuntimeError:
                if turn == 29:
                    raise AdmissionUnavailable('same-card admission unavailable; no kernel attempted')
                time.sleep(2)
                continue
            yield fd
            return


def compile_all(out, spec):
    from optimization.prepared_source import build
    packages = {}
    for key, task in spec['tasks'].items():
        packages[key] = {}
        shapes = [[s[a] for a in task['contract']['shape_axes']] for s in task['shapes']]
        for role, source in task['roles'].items():
            folder = out / 'build' / key / source['candidate']
            receipt = folder / 'receipt.json'
            if not receipt.exists():
                started = time.time()
                try:
                    with admit(out, 'build-' + key + '-' + role) as slot:
                        path = build(key, source['candidate'], shapes, folder, slot=slot, **source['plan'])
                    package = read(path)
                    if package['manifest'] != source['manifest'] or package['plan'] != source['plan']:
                        raise ValueError('compiled package identity mismatch')
                    graphs = {}
                    for shape, row in package['cases'].items():
                        from runner.device_package import checked_graph
                        binaries = checked_graph(row['graph'], len(row['io']))
                        graphs[shape] = {'binaries_sha256': [hashlib.sha256(b).hexdigest() for b in binaries],
                            'calls': row['graph']['calls'], 'workspace': row['graph']['workspace'], 'io': row['io']}
                    value = {'status': 'compiled', **ref(path), 'graphs': graphs}
                except AdmissionUnavailable:
                    raise
                except Exception as error:
                    value = {'status': 'compile_failed', 'error': repr(error)}
                freeze(receipt, {**value, 'started': started, 'seconds': time.time() - started})
            value = read(receipt)
            if value['status'] == 'compiled':
                checked(value)
            packages[key][role] = value
            print('PACKAGE', key, role, value['status'], flush=True)
    freeze(out / 'packages.json', packages)
    return packages


def pair(left, right):
    from runner.timing import benchmark_weekly_pair
    raw = benchmark_weekly_pair(left, right)
    iqrs = []
    for arm in ('reference', 'candidate'):
        v = raw[arm]['wall_group_mean_us']['samples_us']
        q = statistics.quantiles(v, n=4, method='inclusive')
        iqrs.append((q[2] - q[0]) / statistics.median(v))
    return {'ratio': raw['wall_speedup'], 'reference_us': raw['reference']['wall_group_mean_us']['median_us'],
            'candidate_us': raw['candidate']['wall_group_mean_us']['median_us'],
            'stable': max(iqrs) <= .1, 'max_relative_iqr': max(iqrs), 'raw': raw}


def calibrate(call):
    controls = [pair(call, call) for _ in range(2)]
    drift = max(max(c['ratio'], 1 / c['ratio']) - 1 for c in controls)
    return {'controls': controls, 'drift': drift, 'gain': max(.03, 3 * drift),
            'stable': drift <= .1 and all(c['stable'] for c in controls)}


def native(task):
    from optimization.native_baselines import NATIVE
    from optimization.library_baselines import library_call
    if task.key in NATIVE:
        return NATIVE[task.key]
    if task.key == 'residual_rmsnorm_v1':
        return 'contract-equivalent staged PyTorch; rounded U consumed twice', task.reference.reference
    return 'FP32 GEMM -> FP16 C -> FP16 bias D -> FP32 SiLU -> FP16', lambda *v: library_call(task.key, v)


def worker(out, request):
    import torch
    from optimization.prepared_source import prepare
    from runner.device import verify_assigned_device
    from runner.task_registry import get_task_adapter
    from runner.weekly import check_call, inspect_output, tensor_hash, bytes_equal
    spec = read(out / 'protocol.json')
    if sha(out / 'protocol.json') != request['protocol_sha256']:
        raise ValueError('protocol changed')
    for record in spec['source_files']:
        checked(record)
    os.sched_setaffinity(0, {spec['cpu']})
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    device = verify_assigned_device()
    if device['pci_bus_id'] != spec['pci']:
        raise ValueError('different physical card')
    key = request['task']
    task = get_task_adapter(key).task
    definition = spec['tasks'][key]
    packages = read(out / 'packages.json')[key]
    tol = {x: definition['contract']['tolerance'][x] for x in ('atol', 'rtol')}
    label, library = native(task)
    result = {'status': 'started', 'task': key, 'pid': os.getpid(), 'started': time.time(),
        'device': device, 'request': request, 'library': label, 'torch': str(torch.__version__),
        'hip': torch.version.hip, 'architecture': torch.cuda.get_device_properties(0).gcnArchName,
        'cpu_affinity': sorted(os.sched_getaffinity(0)),
        'rows': {}, 'cost': {'checks_seconds': 0., 'timing_seconds': 0.}}
    published = Path('/published/result.json')

    def values(shape, seed=2026, pattern='uniform'):
        return tuple(v.to('cuda') for v in task.reference.make_inputs(
            dict(zip(task.dimensions, shape), seed=seed, pattern=pattern)))

    def bind(role, v):
        if role == 'torch':
            return lambda: library(*v)
        p = packages[role]
        checked(p)
        return prepare(key, definition['roles'][role]['candidate'], p['path'], *v,
                       plan=definition['roles'][role]['plan'])

    with torch.inference_mode():
        for item in definition['shapes']:
            sid = item['shape_id']
            shape = [item[a] for a in task.dimensions]
            row = {'shape': shape, 'checks': {}, 'calibration': {}, 'comparisons': {}, 'cold': {}}
            result['rows'][sid] = row
            good, calls = {}, {}
            start = time.perf_counter()
            for role in ('parent', 'final', 'old', 'torch'):
                if role != 'torch' and packages[role]['status'] != 'compiled':
                    row['checks'][role] = {'passed': False, 'reason': 'compile_failed'}
                    continue
                checks = []
                try:
                    for pattern, seed in [('uniform', 2026), ('uniform', 2027), ('zeros', 0), ('tail_probe', 0)]:
                        v = values(shape, seed, pattern)
                        def fn(*inputs):
                            return bind(role, inputs)()
                        checks.append({'pattern': pattern, 'seed': seed,
                                       **check_call(task, fn, v, **tol)})
                    v = values(shape)
                    original = tuple(x.clone() for x in v)
                    before = time.perf_counter()
                    call = bind(role, v)
                    y = call()
                    torch.cuda.synchronize()
                    row['cold'][role] = time.perf_counter() - before
                    old_output = y.clone()
                    # Keep precisely the same prepared closure while updating its bound inputs.
                    v[0].mul_(.5)
                    for x in v[1:]:
                        x.neg_()
                    updated = tuple(x.clone() for x in v)
                    y2 = call()
                    torch.cuda.synchronize()
                    life = inspect_output(v, updated, y2, task.reference.reference(*v), **tol)
                    life.update(old_output_unchanged=bytes_equal(y, old_output),
                                new_output=y.data_ptr() != y2.data_ptr())
                    if not life['old_output_unchanged'] or not life['new_output']:
                        life['status'] = 'interface_fail'
                    checks.append({'lifecycle': True, **life})
                    for x, old_value in zip(v, original):
                        x.copy_(old_value)
                    calls[role] = call
                    good[role] = all(c['status'] == 'provisional_pass' for c in checks)
                    row['checks'][role] = {'passed': good[role], 'checks': checks, 'input_sha256': tensor_hash(*v)}
                except Exception as error:
                    row['checks'][role] = {'passed': False, 'checks': checks, 'error': repr(error)}
                    good[role] = False
            if key == 'residual_rmsnorm_v1':
                import importlib.util
                probe_path = checked(spec['rounding_probe'])
                module_spec = importlib.util.spec_from_file_location('public_rounding_probe', probe_path)
                module = importlib.util.module_from_spec(module_spec)
                module_spec.loader.exec_module(module)
                fns = {r: (lambda *v, r=r: bind(r, v)()) for r in calls}
                witness = module.residual_witness(shape, fns, task.reference.reference)
                row['rounding_witness'] = witness
                for role in calls:
                    passed = all(w['implementations'][role]['exact_pass'] for w in witness['witnesses'].values())
                    good[role] = good[role] and passed
                    row['checks'][role]['passed'] = good[role]
            result['cost']['checks_seconds'] += time.perf_counter() - start
            # Hash equality asserts all four separately allocated arms use identical values.
            hashes = [v['input_sha256'] for v in row['checks'].values() if v.get('input_sha256')]
            if len(set(hashes)) > 1:
                raise ValueError('arms received different values')
            start = time.perf_counter()
            for role, call in calls.items():
                if good[role]:
                    row['calibration'][role] = calibrate(call)
            # All A/A thresholds are now fixed, before the first cross-arm pair for this shape.
            save(published, result)
            for name, (left, right) in PAIRS.items():
                if not good.get(left) or not good.get(right):
                    row['comparisons'][name] = {'status': 'not_measured', 'reason': 'correctness_or_compile_failed'}
                    continue
                identity = (left != 'torch' and right != 'torch' and
                    definition['roles'][left]['files'] == definition['roles'][right]['files'] and
                    definition['roles'][left]['plan'] == definition['roles'][right]['plan'] and
                    packages[left]['graphs'] == packages[right]['graphs'])
                gain = max(row['calibration'][x]['gain'] for x in (left, right))
                if identity:
                    measured = {'ratio': 1., 'stable': True, 'identity': True, 'status': 'source_identity',
                                'gain': gain, 'reason': 'same exact source, plan and graph'}
                else:
                    measured = {'status': 'measured', 'identity': False, 'gain': gain, **pair(calls[left], calls[right])}
                    measured['stable'] = measured['stable'] and all(row['calibration'][x]['stable'] for x in (left, right))
                row['comparisons'][name] = measured
                save(published, result)
            result['cost']['timing_seconds'] += time.perf_counter() - start
            save(published, result)
            print('SHAPE', key, sid, {r: c['passed'] for r, c in row['checks'].items()}, flush=True)
    result.update(status='completed', finished=time.time())
    save(published, result)


def execute(out, key, window, repeat):
    from optimization import device_worker as device
    work = out / 'runs' / key / window / str(repeat)
    request = {'task': key, 'window': window, 'repeat': repeat, 'protocol_sha256': sha(out / 'protocol.json')}
    freeze(work / 'request.json', request)
    target = work / 'published/result.json'
    if target.exists() and read(target)['status'] == 'completed':
        return read(target)
    for attempt in (1, 2):
        execution = work / ('attempt-' + str(attempt))
        if (execution / 'process.json').exists() or (execution / 'failure.json').exists():
            continue
        published = execution / 'published'
        published.mkdir(parents=True, exist_ok=True)
        with admit(out, key + '-' + window + '-' + str(repeat)) as slot:
            command, bind = device.container(execution, memory='8g')
            command.extend(['--cpuset-cpus', '16', '--env', 'PYTHONPATH=' + str(ROOT)])
            for p in (out, ROOT / 'agent', ROOT / 'analysis', ROOT / 'configs', ROOT / 'tasks', ROOT / 'results/source_candidates'):
                bind(p, p)
            bind(published, '/published', readonly=False)
            bind(work / 'request.json', '/request.json')
            try:
                device.run_container(execution, command, ['-m', 'optimization.linkage_evaluation', 'worker',
                                     '--out', str(out), '--request', '/request.json'], 1800, slot)
            except Exception as error:
                save(execution / 'failure.json', {'error': repr(error)})
            actual = published / 'result.json'
            if actual.exists() and read(actual)['status'] == 'completed':
                freeze(target, read(actual))
                return read(target)
    return {'status': 'platform_failed', 'task': key, 'request': request, 'rows': {}}


def needs_recheck(results):
    for result in results:
        if result['status'] != 'completed':
            continue
        for row in result['rows'].values():
            if any(not c['stable'] for c in row['calibration'].values()):
                return True
            if any(c.get('status') == 'measured' and not c['stable'] for c in row['comparisons'].values()):
                return True
    for sid in set().union(*(r['rows'] for r in results)):
        for name in PAIRS:
            ratios = [r['rows'].get(sid, {}).get('comparisons', {}).get(name, {}).get('ratio') for r in results]
            if all(v is not None for v in ratios) and max(ratios) / min(ratios) - 1 > .1:
                return True
    return False


def run(out):
    from runner.device_pool import binding_environment
    spec = read(out / 'protocol.json')
    for item in spec['source_files']:
        checked(item)
    selected = read(out / 'device-selection.json')['selected']
    bound = binding_environment(selected)
    for k in ('HIP_VISIBLE_DEVICES', 'HLK_DEVICE_INDEX', 'HLK_DEVICE_PCI'):
        os.environ[k] = bound[k]
    # Bind before importing isolation/device: importing torch may initialize HIP's mask.
    # The override affects this evaluator process only; production remains untouched.
    from optimization import isolation
    isolation.IMAGE = spec['runtime_image']
    subprocess.run(['docker', 'image', 'inspect', spec['runtime_image']], check=True, capture_output=True, timeout=30)
    from runner.device import verify_assigned_device
    verify_assigned_device()  # fail once before dispatch if the runtime binding is invalid
    started = time.time()
    freeze(out / 'start.json', {'started': started}) if not (out / 'start.json').exists() else None
    compile_all(out, spec)
    for key in spec['tasks']:
        initial = [execute(out, key, 'main', repeat) for repeat in range(3)]
        retry = needs_recheck(initial)
        freeze(out / 'runs' / key / 'stability-decision.json',
               {'recheck': retry, 'rule': 'frozen A/A, IQR or three-process spread instability; never outcome sign'})
        if retry:
            for repeat in range(3):
                execute(out, key, 'stability', repeat)
        print('TASK_COMPLETE', key, 'recheck', retry, flush=True)
    freeze(out / 'completion.json', {'finished': time.time(), 'model_requests': 0})
    summarize(out)


def summarize(out):
    spec = read(out / 'protocol.json')
    summary, flat = {}, []
    for key, task in spec['tasks'].items():
        decision_path = out / 'runs' / key / 'stability-decision.json'
        retry = decision_path.exists() and read(decision_path)['recheck']
        window = 'stability' if retry else 'main'
        results = []
        for repeat in range(3):
            path = out / 'runs' / key / window / str(repeat) / 'published/result.json'
            results.append(read(path) if path.exists() else {'rows': {}, 'status': 'missing'})
        shapes = {}
        for item in task['shapes']:
            sid = item['shape_id']
            comparisons = {}
            for name in PAIRS:
                cells = [r['rows'].get(sid, {}).get('comparisons', {}).get(name, {}) for r in results]
                ratios = [c.get('ratio') for c in cells]
                all_present = all(x is not None for x in ratios)
                identity = all(c.get('identity', False) for c in cells)
                spread = max(ratios) / min(ratios) - 1 if all_present else None
                stable = [c.get('stable', False) and spread is not None and spread <= .1 for c in cells]
                gains = [c.get('gain', .03) for c in cells]
                state = verdict(ratios, gains, stable, identical=identity)
                comparisons[name] = {'ratio': 1. if identity else geometric(ratios),
                    'process_ratios': ratios, 'gains': gains, 'spread': spread,
                    'stable': all(stable), 'verdict': state}
                flat.append({'task': key, 'shape_id': sid, 'shape': 'x'.join(str(item[a]) for a in task['contract']['shape_axes']),
                    'shape_role': 'target' if sid == task['target'] else 'regression' if sid == task['regression'] else 'other_registered',
                    'window': window, 'comparison': name, 'ratio': comparisons[name]['ratio'],
                    'process0': ratios[0], 'process1': ratios[1], 'process2': ratios[2],
                    'stable': all(stable), 'verdict': state,
                    'parent': task['roles']['parent']['candidate'], 'final': task['roles']['final']['candidate'],
                    'old': task['roles']['old']['candidate']})
            shapes[sid] = comparisons
        metrics = {}
        for name in PAIRS:
            values = [shapes[s['shape_id']][name]['ratio'] for s in task['shapes']]
            present = [(s['shape_id'], shapes[s['shape_id']][name]['ratio']) for s in task['shapes']
                       if shapes[s['shape_id']][name]['ratio'] is not None]
            metrics[name] = {'complete_set_gm': geometric(values), 'present': len(present), 'required': 8,
                'worst': min(present, key=lambda x: x[1]) if present else None,
                'stable_complete_set': all(shapes[s['shape_id']][name]['stable'] for s in task['shapes']),
                'counts': {v: sum(shapes[s['shape_id']][name]['verdict'] == v for s in task['shapes'])
                           for v in ('win', 'tie', 'loss', 'mixed', 'unconfirmed', 'identity_1.0')}}
        summary[key] = {'window': window, 'stability_recheck': retry, 'shapes': shapes, 'metrics': metrics,
            'correctness': {role: {'passed_shape_processes': sum(r['rows'].get(s['shape_id'], {}).get('checks', {}).get(role, {}).get('passed', False)
                for r in results for s in task['shapes']), 'required': 24} for role in ('parent', 'final', 'old', 'torch')}}
    builds = list((out / 'build').glob('*/*/receipt.json'))
    processes = list((out / 'runs').glob('*/*/*/attempt-*/process.json'))
    results = list((out / 'runs').glob('*/*/*/published/result.json'))
    cost = {'new_model_requests': 0, 'new_model_tokens': 0,
        'build_attempts': len(builds), 'build_seconds': sum(read(p)['seconds'] for p in builds),
        'worker_processes': len(processes), 'worker_process_seconds': sum(read(p).get('seconds', 0) for p in processes),
        'checks_seconds': sum(read(p).get('cost', {}).get('checks_seconds', 0) for p in results),
        'timing_seconds': sum(read(p).get('cost', {}).get('timing_seconds', 0) for p in results),
        'elapsed_wall_seconds': read(out / 'completion.json')['finished'] - read(out / 'start.json')['started']
                    if (out / 'completion.json').exists() else None,
        'note': 'build wall includes admission/compiler; check/timing included in worker wall, never add as disjoint total'}
    output = {'version': spec['version'], 'protocol_sha256': sha(out / 'protocol.json'), 'pci': spec['pci'],
              'tasks': summary, 'new_cost': cost, 'private_inputs_accessed': False, 'production_changes': False}
    save(out / 'summary.json', output)
    with (out / 'shapes.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    lines = ['# K7 生成—模型优化联动：公开全形状独立复测', '',
        f"物理卡 `{spec['pci']}`；协议 `{sha(out / 'protocol.json')}`。", '',
        '八题各覆盖注册 D01–D08，每形状三个新进程。D07 为优化目标，D05 为回归；其他六形状同属已知公开开发集，不能称未见盲样。', '',
        '比值为左侧耗时/右侧耗时；>1 表示右侧更快。每形状先取三进程比值的几何均值，再对完整八形状等权几何平均。缺项不计算完整集合 GM。', '',
        '| 任务 | 父/最终 | PyTorch/父 | PyTorch/最终 | 旧交付/最终 | 窗口 |',
        '|---|---:|---:|---:|---:|---|']
    def fmt(v):
        return '缺项' if v is None else f'{v:.4f}×'
    for key, t in summary.items():
        lines.append('| ' + key + ' | ' + ' | '.join(fmt(t['metrics'][n]['complete_set_gm']) for n in PAIRS) + ' | ' + t['window'] + ' |')
    lines += ['', '数值列包含全部有效测量；稳定性、最差形状、胜平负/混合/未确认、每进程比值和正确性覆盖见 summary.json 与 shapes.csv。若稳定性不完整，GM 仅为描述值，不能据此宣称稳定收益。', '',
        '源码相同且 plan/设备图相同的父/最终增量固定为 1.0；测量噪声不算模型贡献。旧交付是固定 submission 的独立参照，不假设与 K7 有父子谱系；旧盲评数字未用于本轮收益。', '',
        '正常入口为 optimization.prepared_source.prepare，编译/准备在稳态外，每次计时均重新分配输出和图工作区，执行全部发射；Event 单次结果保留，结论统一使用预登记 wall 完整调用。冷加载与首次调用单列，未择最快计时器。', '',
        '原始文件：protocol.json（身份/契约/形状/规则/历史模型成本）、packages.json（源码—编译图）、runs/（请求、三进程逐次原始计时、A/A、验对及失败）、admission/（八卡负载）、sources/ 与 provenance/（原源码和模型回执）。', '',
        '本轮新增模型请求/令牌均为零。历史选中 F3 轨迹及 Residual 复用成本逐题保留；完整反馈研究与 K7 生成成本另列，不能重复相加。', '',
        '新评测成本：`' + json.dumps(cost, ensure_ascii=False) + '`。', '',
        '本次只评价公开开发形状上的联动效果，不改 production，不读取任何私有最终输入；不代表旧盲评复现、导师签认、独立人员复现或用户掌握。', '',
        '复算（不需要 GPU）：', '', '```bash',
        'python -m optimization.linkage_evaluation summarize --out <本观测目录>', '```', '',
        '原环境恢复未完成进程（已完成结果自动复用，不覆盖）：', '', '```bash',
        'cd /srv/shaowenjie-storage/hlk', 'source env/activate.sh', 'export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1',
        'python -m optimization.linkage_evaluation run --out ' + str(out), '```', '',
        '全新复现必须另选观测目录，先 freeze，再 run；freeze 会重新扫八卡并核验原回执。计时与源码规则保持不变。', '',
        '本观测镜像（仅本轮进程内覆盖，不改全局固定镜像）：`' + spec.get('runtime_image', '原固定镜像') + '`。恢复镜像后执行：', '',
        '```bash', 'python -m optimization.linkage_evaluation freeze --out <新公开观测目录> --image ' + spec.get('runtime_image', ''),
        'python -m optimization.linkage_evaluation run --out <新公开观测目录>', '```', '']
    (out / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'tasks': len(summary), 'summary': str(out / 'summary.json'), 'cost': cost}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'run', 'worker', 'summarize'))
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--image', help='explicit observation-only recovered Docker image identity')
    args = parser.parse_args()
    if args.action == 'worker':
        worker(args.out, read(args.request))
    elif args.action == 'freeze':
        register(args.out, args.image)
    else:
        {'run': run, 'summarize': summarize}[args.action](args.out)


if __name__ == '__main__':
    main()
