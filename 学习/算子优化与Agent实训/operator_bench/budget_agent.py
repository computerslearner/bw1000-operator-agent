"""Bounded development decisions shared by the FP32 operator task adapters."""
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class BudgetTask:
    parameter: str
    values: tuple
    baseline: int
    contract: Callable
    evaluate: Callable
    choose: Callable
    validate: Callable
    score: Callable
    sources: tuple
    prepare: Callable | None = None


def observed_score(baseline, candidate, shape_ids, score_ids):
    expected = set(shape_ids)
    if not baseline.get('correct') or not candidate.get('correct'):
        return None
    if set(baseline.get('shapes', {})) != expected or set(candidate.get('shapes', {})) != expected:
        return None
    for sid in expected:
        a, b = baseline['shapes'][sid], candidate['shapes'][sid]
        if not a.get('input_sha256') or a.get('input_sha256') != b.get('input_sha256'):
            return None
        for entry in (a, b):
            v = entry.get('wall_us')
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                return None
    ratios = [baseline['shapes'][sid]['wall_us']/candidate['shapes'][sid]['wall_us'] for sid in score_ids]
    if any(not math.isfinite(r) or r <= 0 for r in ratios):
        return None
    return math.exp(sum(math.log(r) for r in ratios)/len(ratios))


def _snapshots(work, files):
    directory = work/'sources'
    directory.mkdir()
    records = {}
    for name in files:
        data = (ROOT/name).read_bytes()
        h = hashlib.sha256(data).hexdigest()
        p = directory/(h+Path(name).suffix)
        p.write_bytes(data)
        records[name] = dict(sha256=h, snapshot=str(p))
    return records


def _unchanged(records):
    for name, item in records.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('source changed during run: '+name)


def run_budget(task, mode, budget, output, *, common_conditions=None):
    if mode not in ('fixed', 'live') or type(budget) is not int or not 1 <= budget <= 2:
        raise ValueError('mode=fixed/live and budget=1/2 required')
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    work = output.parent/(output.stem+'-artifacts')
    if work.exists():
        raise FileExistsError(work)
    with output.open('x', encoding='utf-8') as f:
        f.write('{}\n')
    work.mkdir()
    started = time.perf_counter()
    result = dict(status='running', mode=mode, formal_evidence=False, contract=task.contract(),
                  recorded_at=datetime.now(timezone.utc).isoformat(), budget=budget, budget_used=0,
                  history=[], attempts=[], model_messages=[], best_valid=None,
                  sources=_snapshots(work, task.sources), artifact_dir=str(work), reliable_gain_rule=None,
                  budget_rule='Every decision attempt consumes one slot, including errors and duplicates; no automatic retries.')
    if common_conditions is not None:
        result['common_conditions'] = common_conditions

    def save():
        result['elapsed_seconds'] = time.perf_counter()-started
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

    try:
        if task.prepare is not None:
            preparation_start = time.perf_counter()
            try:
                result['preparation'] = task.prepare()
            finally:
                result['preparation_seconds'] = time.perf_counter()-preparation_start
            _unchanged(result['sources'])
        baseline = task.evaluate(task.baseline, work/f'baseline-{task.parameter}{task.baseline}')
        result['history'].append(baseline)
        _unchanged(result['sources'])
        if task.score(baseline, baseline) is None:
            raise ValueError('baseline invalid; no model request or candidate ranking allowed')
        baseline['score'] = 1.0
        result['best_valid'] = {task.parameter: task.baseline, 'score': 1.0}
        save()
        tested = {task.baseline}
        for attempt_id in range(budget):
            if not set(task.values)-tested:
                break
            result['budget_used'] += 1
            attempt = dict(attempt_id=attempt_id+1, status='error')
            attempt_start = time.perf_counter()
            try:
                if mode == 'live':
                    decision, record = task.choose(result['history'])
                    result['model_messages'].append(record)
                else:
                    decision = {task.parameter: min(set(task.values)-tested), 'reason': 'fixed ascending parameter order'}
                decision = task.validate(decision)
                attempt['decision'] = decision
                value = decision[task.parameter]
                if value in tested:
                    raise ValueError('duplicate candidate consumes a decision slot without retiming')
                tested.add(value)
                _unchanged(result['sources'])
                tool_start = time.perf_counter()
                try:
                    measured = task.evaluate(value, work/f'attempt-{attempt_id+1}-{task.parameter}{value}')
                finally:
                    attempt['tool_seconds'] = time.perf_counter()-tool_start
                _unchanged(result['sources'])
                measured['reason'] = decision['reason']
                observed = task.score(baseline, measured)
                measured['score'] = observed
                result['history'].append(measured)
                attempt.update(status='provisional_pass' if observed is not None else 'invalid_candidate', score=observed)
                if observed is not None and observed > result['best_valid']['score']:
                    result['best_valid'] = {task.parameter: value, 'score': observed}
            except Exception as error:
                attempt.update(error=str(error), error_class=type(error).__name__)
                result['history'].append({task.parameter: attempt.get('decision', {}).get(task.parameter),
                                          'correct': False, 'status': 'decision_error', 'error': str(error)})
                if hasattr(error, 'model_record'):
                    result['model_messages'].append(error.model_record)
            attempt['elapsed_seconds'] = time.perf_counter()-attempt_start
            result['attempts'].append(attempt)
            _unchanged(result['sources'])
            save()
        result.update(status='development_complete',
                      stop_reason='space_exhausted' if not set(task.values)-tested else 'budget_exhausted')
    except Exception as error:
        result.update(status='error', error=str(error), best_valid=None)
    result['costs'] = dict(baseline_in_new_candidate_budget=False,
                          preparation_seconds=result.get('preparation_seconds', 0),
                          baseline_tool_seconds=result['history'][0]['elapsed_seconds'] if result['history'] else 0,
                          candidate_tool_seconds=sum(a.get('tool_seconds', 0) for a in result['attempts']),
                          model_seconds=sum(r.get('request_seconds', 0) for r in result['model_messages']),
                          note='Tool times include process startup, compile/load, validation and normal timings; not kernel latency.')
    save()
    return result
