"""Development-only OP06 adapter: one BK parameter, real tools, bounded decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from .advanced_f32_check import MATMUL_SHAPES
from .agent import request_decision
from .budget_agent import BudgetTask, observed_score, run_budget

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {16: 'matmul_f32_row_bk16', 32: 'matmul_f32_row_bk32'}
SOURCE_FILES = ['operator_bench/matmul_f32_agent.py', 'operator_bench/agent.py', 'operator_bench/budget_agent.py',
                'exercises/advanced_f32_cuda.cu', 'operator_bench/benchmark_f32.py',
                'operator_bench/advanced_f32_check.py', 'operator_bench/advanced_f32_reference.py',
                'operator_bench/advanced_f32_cuda.py', 'tests/test_matmul_f32_agent.py']


def contract():
    return dict(task_id='OP06', spec_version='weekly-v2.0', numeric_profile='F32-v1',
                input_dtype='float32', accumulation_dtype='float32', output_dtype='float32',
                tf32=False, autocast=False, reference='torch.matmul with IEEE FP32',
                bm=16, bn=16, block=256, load_layout='row_col', baseline_bk=16,
                allowed_bks=list(VARIANTS), variants=VARIANTS,
                shapes={f'G{i+1:02d}': list(s) for i, s in enumerate(MATMUL_SHAPES)},
                seeds=[2026, 2027], timing_seed=2026, correctness_cases=18,
                score_shapes=['G06', 'G07'], score_metric='wall baseline/candidate geometric mean',
                rounds=3, tolerance_status='provisional', atol=1e-4, rtol=1e-4,
                shared_prior='Row-load templates developed using H1/H2; this is not a blinded study.',
                evidence_class='development integration; formal protocol and reliable-gain rule pending')


def validate_bk(value):
    if (not isinstance(value, dict) or set(value) != {'bk', 'reason'}
            or type(value['bk']) is not int or value['bk'] not in VARIANTS
            or not isinstance(value['reason'], str) or not value['reason'].strip()
            or len(value['reason']) > 1000):
        raise ValueError('return only bk=16/32 and a nonempty reason of at most 1000 characters')
    return dict(value)


def choose_bk(history, *, shared_conditions=None):
    schema = dict(type='object', properties=dict(bk=dict(type='integer', enum=list(VARIANTS)),
                  reason=dict(type='string', minLength=1, maxLength=1000)),
                  required=['bk', 'reason'], additionalProperties=False)
    feedback = [{key: r[key] for key in ('bk', 'correct', 'score', 'status', 'shapes', 'error', 'reason') if key in r}
                for r in history]
    prompt = dict(contract=contract(), history=feedback,
                  remaining_bks=[bk for bk in VARIANTS if bk not in {r.get('bk') for r in history}])
    if shared_conditions is not None:
        prompt['shared_priors'] = shared_conditions['tasks']['OP06']['shared_priors']
    instruction = ('You choose one BK parameter for the registered FP32 CUDA MatMul templates. '
                   'Read the measured baseline and history. Minimize the geometric mean wall latency '
                   'on G06/G07 while passing all eight shapes and special cases. '
                   'Choose only an untested remaining_bk; BM, BN, block and load layout are fixed. '
                   'Return only JSON with bk and a short reason. Do not invent measurements, '
                   'modify source, submit commands, or claim success before tool results.')
    return request_decision(prompt, instruction, schema, validate_bk)


def score(baseline, candidate):
    return observed_score(baseline, candidate, contract()['shapes'], contract()['score_shapes'])


def evaluate_bk(bk, directory):
    """Run the existing evaluator in separate processes; retain every shape and log."""
    if type(bk) is not int or bk not in VARIANTS:
        raise ValueError('unregistered BK')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    cuda_sha = hashlib.sha256((ROOT/'exercises/advanced_f32_cuda.cu').read_bytes()).hexdigest()
    shapes, jobs = {}, []
    for index, shape in enumerate(MATMUL_SHAPES):
        sid = f'G{index+1:02d}'
        output = directory/(sid.lower()+'.json')
        command = [sys.executable, '-B', '-m', 'operator_bench.benchmark_f32',
                   '--task', VARIANTS[bk], '--shape-id', str(index), '--block', '256',
                   '--seed', '2026', '--rounds', '3', '--output', str(output)]
        job_start = time.perf_counter()
        entry = dict(status='error', correct=False, file=str(output))
        job = dict(shape_id=sid, command=command)
        try:
            proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                  encoding='utf-8', timeout=300)
            output.with_suffix('.log').write_text(proc.stdout+proc.stderr, encoding='utf-8')
            job['returncode'] = proc.returncode
            raw = json.loads(output.read_text(encoding='utf-8')) if output.exists() else {}
            validation = raw.get('validation', {})
            if (proc.returncode != 0 or not raw.get('correct') or not validation.get('correct')
                    or validation.get('cases') != 18 or validation.get('atol') != 1e-4
                    or validation.get('rtol') != 1e-4 or raw.get('numeric_profile') != 'F32-v1'
                    or raw.get('task') != VARIANTS[bk] or raw.get('shape') != list(shape)
                    or raw.get('bk') != bk or raw.get('load_layout') != 'row_col'
                    or raw.get('source_sha256') != cuda_sha
                    or len(raw.get('rounds', [])) != 3
                    or len(validation.get('case_results', [])) != 18
                    or any(c.get('over_threshold_count') != 0 for c in validation.get('case_results', []))):
                raise ValueError('tool failed or returned incompatible validation/metadata')
            entry.update(status='provisional_pass', correct=True,
                         wall_us=raw['wall_group_mean_us'], event_us=raw['event_single_us'],
                         input_sha256=raw['input_sha256'], compile_or_load_seconds=raw['compile_or_load_seconds'])
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
            entry['error'] = str(error)
            if isinstance(error, subprocess.TimeoutExpired):
                job['timeout_seconds'] = 300
                output.with_suffix('.log').write_text(str(error), encoding='utf-8')
        job['elapsed_seconds'] = time.perf_counter()-job_start
        shapes[sid] = entry
        jobs.append(job)
    return dict(bk=bk, correct=all(e['correct'] for e in shapes.values()), shapes=shapes,
                jobs=jobs, elapsed_seconds=time.perf_counter()-started)


def run(mode, budget, output, conditions=None):
    metadata = None
    evaluate, choose, prepare = evaluate_bk, choose_bk, None
    sources = list(SOURCE_FILES)
    if conditions is not None:
        from . import fixed_live_conditions as shared
        c, metadata, path = shared.binding(conditions, 'OP06', budget)
        def evaluate(value, directory):
            r = evaluate_bk(value, directory)
            shared.validate_measurement(c, 'OP06', r)
            return r
        def choose(history):
            shared.validate_model(c)
            decision, record = choose_bk(history, shared_conditions=c)
            shared.validate_response(c, record)
            return decision, record
        prepare = lambda: shared.prepare_runtime(c, 'OP06')
        sources += ['operator_bench/fixed_live_conditions.py', 'tests/test_fixed_live_conditions.py', path]
    # Bind the same checked evaluator/feedback for fixed and live groups.
    task = BudgetTask('bk', tuple(VARIANTS), 16, contract, evaluate, choose,
                      validate_bk, score, tuple(sources), prepare=prepare)
    return run_budget(task, mode, budget, output, common_conditions=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['contract', 'fixed', 'live'], default='contract')
    parser.add_argument('--budget', type=int, choices=[1, 2], default=1)
    parser.add_argument('--output')
    parser.add_argument('--conditions', help='common comparison configuration; declared budget must match')
    args = parser.parse_args()
    if args.mode == 'contract':
        print(json.dumps(contract(), ensure_ascii=False, indent=2))
        return
    if not args.output:
        parser.error('fixed/live requires a new --output observation path')
    # Share the existing MatMul tool lock; do not wait behind another benchmark.
    import fcntl
    lock = ROOT/'temp/matmul-benchmark.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run(args.mode, args.budget, args.output, args.conditions)
    print(json.dumps({k: result[k] for k in ('status', 'budget_used', 'best_valid')}, ensure_ascii=False))
    raise SystemExit(0 if result['status'] == 'development_complete' else 1)


if __name__ == '__main__': main()
