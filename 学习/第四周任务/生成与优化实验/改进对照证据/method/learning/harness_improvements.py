"""Public context and checked feedback for the isolated learning experiment."""
import ast
import hashlib
import json


OPTIMIZATION_SYSTEM = """Optimize full invocation time on BW1000 gfx936/wave64, subject to
the unchanged numerical, I/O and zero-regression gates. The timing_contract is authoritative:
the trusted launcher executes exported device code; candidate Python wrappers are not timed.
Compilation and profiling are separate from normal timing; normal output/workspace allocation
is included. Use the supplied parent source, paired measurements, launch records and frozen
operator skill. All targets share one module; general dimension/alignment/resource dispatch is
allowed. You may rewrite algorithms, kernels, grid, tile, thread mapping, reduction, memory,
private/shared storage and helpers supported by the installed Python/TileLang exporter.
Keep FP32 intermediate semantics and prove column ownership, reduction coverage and tail masks.
No PyTorch computation, test answers, external code or changes to trusted evaluation.
First select up to three testable directions and choose one; explain source changes, evidence IDs,
affected shapes, expected launch geometry and falsification conditions in the proposal.
Use existing compact evidence first; request missing details in batches. More evidence is allowed
when needed. Do not invent API calls or leave placeholder functions. On failure address the earliest
verified error. Missing hardware counters mean unknown, not measured occupancy or bandwidth.
Independent profiled kernel time and benchmark wall time must not be subtracted to prove CPU cost.
After repeated ties/regressions in one direction, choose another evidence-supported direction or
explain stopping. Do not fill the candidate budget with equivalent graphs or wrapper-only edits.
The host checks actual changes, all development cases, paired speed and final fresh inputs.
Performance predictions are hypotheses; actual tool receipts determine acceptance."""


def optimization_api(text):
    return text.replace('this task values correctness and executable code, not speed.',
                        'correctness and executable code are mandatory gates; optimize paired full-call time after passing them.')


def timing_contract(task, report):
    backends = sorted({row.get('launch_backend', 'unknown')
                       for row in report.get('compile', {}).get('shapes', [])})
    return {
        'schema': 'learning-timing-contract-v1',
        'execution_backend': report.get('execution_backend'),
        'launch_binding': report.get('launch_binding'),
        'launch_backends': backends,
        'timed_path': 'trusted exported-device launcher with fresh normal output and required workspace allocation',
        'candidate_python_wrapper_timed': False,
        'outside_timer': ['input creation', 'compilation', 'source validation', 'hipprof'],
        'sampling': 'weekly-v2.0: 3 rounds; wall 5 groups x 50 invocations/round; synchronize before and after each group',
        'primary_metric': 'median of wall group mean microseconds',
        'diagnostic_only': 'separate Event singles and hipprof traces; no additive decomposition with wall',
        'reference': ('torch.sum(x, dim=-1, keepdim=True, dtype=torch.float32)' if task == 'reduce_sum_v1'
                      else 'torch.softmax(x.float(), dim=-1).half(); includes both conversions'),
        'editable_effective_scope': ['exported kernels', 'launch grid/block/arguments/order', 'workspace', 'general shape dispatch'],
        'launcher_change_policy': 'a different trusted launcher is a separate experiment; re-evaluate and retime every implementation',
    }


def graph_identity(package, contract):
    # Include actual I/O, all invocations, binary, workspace and timing boundary.
    payload = {'cases': {k: {'graph': v['graph'], 'io': v['io']} for k, v in package['cases'].items()},
               'timing_contract': contract}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def launch_summary(package, shape_map):
    result = {}
    for sid, shape in shape_map.items():
        row = package['cases']['x'.join(map(str, shape))]
        result[sid] = {'calls': [{k: c[k] for k in ('grid', 'block', 'shared', 'args')}
                                for c in row['graph']['calls']], 'workspace': row['graph']['workspace']}
    return result


def change_feedback(parent, candidate, shape_map, claimed_shapes=None, expected_launches=None):
    changed = []
    for sid, shape in shape_map.items():
        key = 'x'.join(map(str, shape))
        a, b = parent['cases'][key], candidate['cases'][key]
        if a['graph'] != b['graph'] or a['io'] != b['io']:
            changed.append(sid)
    actual = launch_summary(candidate, shape_map)
    mismatches = []
    for sid, expected in (expected_launches or {}).items():
        if sid not in actual:
            mismatches.append({'shape_id': sid, 'reason': 'unknown shape claim'})
            continue
        calls = actual[sid]['calls']
        if 'kernel_count' in expected and expected['kernel_count'] != len(calls):
            mismatches.append({'shape_id': sid, 'field': 'kernel_count', 'expected': expected['kernel_count'], 'actual': len(calls)})
        for key in ('block', 'grid'):
            if key in expected and (len(calls) != 1 or calls[0][key] != expected[key]):
                mismatches.append({'shape_id': sid, 'field': key, 'expected': expected[key], 'actual': [c[key] for c in calls]})
    return {'actual_changed_shapes': changed, 'claimed_changed_shapes': claimed_shapes,
            'undeclared_changed_shapes': sorted(set(changed) - set(claimed_shapes or [])) if claimed_shapes is not None else None,
            'unchanged_claimed_shapes': sorted(set(claimed_shapes or []) - set(changed)) if claimed_shapes is not None else None,
            'launch_prediction_mismatches': mismatches, 'actual_launches': actual,
            'note': 'All development shapes are still checked; prediction mismatch does not itself reject a correct, faster source.'}


def reject_placeholders(files):
    """Reject called functions whose only executable statement is an explicit stub."""
    for name, data in files.items():
        tree = ast.parse(data.decode(), filename=name)
        called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name not in called:
                continue
            body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                                and isinstance(n.value.value, str))]
            if len(body) != 1 or not isinstance(body[0], ast.Raise) or not isinstance(body[0].exc, ast.Call):
                continue
            error = body[0].exc
            error_name = error.func.id if isinstance(error.func, ast.Name) else ''
            literals = ' '.join(str(x.value) for x in error.args if isinstance(x, ast.Constant)).lower()
            if error_name == 'NotImplementedError' or any(x in literals for x in ('placeholder', 'not implemented', 'todo')):
                raise ValueError(f'{name}:{node.lineno}: called placeholder {node.name}; replace it with an implemented API. '
                                 'Thread binding API: T.get_thread_binding(); compiler and full numerical checks remain mandatory.')


def public_state(records, parent, best, submissions):
    rows = []
    for cid, record in records.items():
        if cid == parent:
            continue
        rows.append({'candidate_id': cid, 'parent_id': record.get('proposal', {}).get('parent_id'),
                     'direction': record.get('proposal', {}).get('hypothesis', '')[:300],
                     'passed': record.get('passed'), 'equivalent_to': record.get('equivalent_to'),
                     'actual_changed_shapes': record.get('change_feedback', {}).get('actual_changed_shapes'),
                     'comparison': {k: v for k, v in record.get('comparison', {}).items() if k != 'windows'},
                     'failure': record.get('failure', '')[-450:]})
    return {'current_best': best, 'submissions_used': submissions, 'submissions_remaining': max(0, 5-submissions),
            'tested': rows, 'reminder': 'Choose a new supported direction after repeated no-gain evidence, or explain stopping.'}
