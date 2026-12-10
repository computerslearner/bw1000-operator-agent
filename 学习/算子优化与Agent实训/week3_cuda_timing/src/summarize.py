"""Derive the three-Shape table and outlier labels without changing raw evidence."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def outlier_fences(values):
    """Tukey 1.5 IQR fences; inclusive, linearly interpolated quartiles."""
    if len(values) < 2 or not all(math.isfinite(x) for x in values):
        raise ValueError('at least two finite samples required')
    q1, _, q3 = statistics.quantiles(values, n=4, method='inclusive')
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    root = args.results.resolve(strict=True)
    outputs = [root/n for n in ['shape_baselines.csv', 'annotated_event_samples.csv', 'outlier_summary.json']]
    if any(p.exists() for p in outputs):
        raise FileExistsError('Derived reports already exist; preserve this observation')
    raw = root/'raw_event_samples.csv'
    report = json.loads((root/'summary.json').read_text())
    assert report['correct'] and not report['cpu_wall_clock_used']
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == report['csv_sha256']
    with raw.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    expected_keys = {(phase, str(n), str(g), str(r)) for phase in ['candidate', 'reference']
                     for n in report['sizes'] for g in range(1, report['groups']+1)
                     for r in range(1, report['repeats']+1)}
    assert len(rows) == len(expected_keys)
    assert {(r['phase'], r['n'], r['group'], r['repeat']) for r in rows} == expected_keys
    summaries = {}
    groups = []
    for s in report['summaries']:
        selected = [r for r in rows if r['phase'] == s['phase'] and int(r['n']) == s['n']]
        values = [float(r['event_ms']) for r in selected]
        assert all(math.isfinite(x) and x > 0 for x in values)
        assert math.isclose(statistics.median(values), s['median_event_ms'], rel_tol=1e-12)
        assert math.isclose(statistics.quantiles(values, n=10, method='inclusive')[8], s['p90_event_ms'], rel_tol=1e-12)
        low, high = outlier_fences(values)
        count = 0
        for r in selected:
            value = float(r['event_ms'])
            label = 'low' if value < low else 'high' if value > high else 'normal'
            r.update(outlier=label, lower_fence_ms=low, upper_fence_ms=high)
            count += label != 'normal'
        summaries[(s['phase'], s['n'])] = {**s, 'outlier_count':count}
        groups.append({'phase':s['phase'], 'n':s['n'], 'lower_fence_ms':low,
                       'upper_fence_ms':high, 'outlier_count':count, 'samples':len(values)})
    table = []
    for n in report['sizes']:
        row = {'shape':f'[{n}]', 'dtype':'float32', 'block':report['block'],
               'warmup_each':report['warmup'], 'groups_each':report['groups'],
               'repeats_per_group':report['repeats'], 'samples_each':report['groups']*report['repeats']}
        for phase, prefix in [('candidate','baseline'),('reference','reference')]:
            s = summaries[(phase,n)]
            row.update({prefix+'_median_event_ms':s['median_event_ms'], prefix+'_p90_event_ms':s['p90_event_ms'],
                        prefix+'_outliers':s['outlier_count']})
        table.append(row)
    for path, data in zip(outputs[:2], [table, rows]):
        with path.open('x', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    with outputs[2].open('x', encoding='utf-8') as stream:
        json.dump({'method':'Tukey 1.5 IQR; per phase and Shape; inclusive quartiles; strict outside fences',
                   'raw_csv_sha256':report['csv_sha256'], 'samples_removed':0,
                   'statistics_include_all_samples':True, 'groups':groups}, stream, indent=2)
        stream.write('\n')
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == report['csv_sha256']
    print(json.dumps({'shapes':len(table), 'annotated_samples':len(rows),
                      'outliers':sum(g['outlier_count'] for g in groups), 'samples_removed':0}))


if __name__ == '__main__':
    main()
