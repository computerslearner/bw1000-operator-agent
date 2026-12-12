"""Independently recompute public linkage ratios from raw wall samples; no GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from optimization.linkage_evaluation import PAIRS, geometric, read, verdict


def samples(pair, arm):
    raw = pair['raw']
    values = [r['elapsed_us'] for r in raw['samples']
              if r['implementation'] == arm and r['metric'] == 'wall_group_mean_us']
    if len(values) != 15 or values != raw[arm]['wall_group_mean_us']['samples_us']:
        raise ValueError('missing or inconsistent raw wall observations')
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('nonpositive/nonfinite wall observation')
    median = statistics.median(values)
    if not math.isclose(median, raw[arm]['wall_group_mean_us']['median_us'], rel_tol=1e-12):
        raise ValueError('stored median differs from raw observations')
    q = statistics.quantiles(values, n=4, method='inclusive')
    return median, (q[2] - q[0]) / median


def measured(pair):
    left, liqr = samples(pair, 'reference')
    right, riqr = samples(pair, 'candidate')
    ratio = left / right
    if not math.isclose(pair['ratio'], ratio, rel_tol=1e-12):
        raise ValueError('stored pair ratio differs from raw observations')
    return ratio, max(liqr, riqr) <= .1


def calibration(control):
    if len(control['controls']) != 2:
        raise ValueError('requires two A/A controls')
    pairs = [measured(p) for p in control['controls']]
    drift = max(max(r, 1 / r) - 1 for r, _ in pairs)
    return max(.03, 3 * drift), drift <= .1 and all(s for _, s in pairs)


def source_audit(out, spec):
    seen = set()
    for task in spec['tasks'].values():
        for role in task['roles'].values():
            cid = role['candidate']
            if cid in seen:
                continue
            seen.add(cid)
            folder = out / 'sources' / cid
            manifest_bytes = (folder / 'manifest.json').read_bytes()
            if hashlib.sha256(manifest_bytes).hexdigest() != role['manifest']:
                raise ValueError('source manifest changed: ' + cid)
            manifest = json.loads(manifest_bytes)
            if manifest['candidate_id'] != cid or manifest['files'] != role['files']:
                raise ValueError('source identity mismatch')
            for name, digest in role['files'].items():
                if hashlib.sha256((folder / 'source' / name).read_bytes()).hexdigest() != digest:
                    raise ValueError('source bytes changed: ' + cid)
            if manifest['parent_id'] is not None:
                if hashlib.sha256((folder / 'change.diff').read_bytes()).hexdigest() != manifest['patch_sha256']:
                    raise ValueError('source patch changed')
    return len(seen)


def recompute(out):
    spec, stored = read(out / 'protocol.json'), read(out / 'summary.json')
    digest = hashlib.sha256((out / 'protocol.json').read_bytes()).hexdigest()
    if stored['protocol_sha256'] != digest:
        raise ValueError('summary/protocol binding changed')
    unique_sources = source_audit(out, spec)
    tasks, raw_pairs = {}, 0
    for task, definition in spec['tasks'].items():
        saved = stored['tasks'][task]
        window = saved['window']
        processes = [read(out / 'runs' / task / window / str(i) / 'published/result.json') for i in range(3)]
        if any(p['status'] != 'completed' or p['request']['protocol_sha256'] != digest
               or p['device']['pci_bus_id'] != spec['pci'] for p in processes):
            raise ValueError('incomplete process or wrong source/device/protocol binding')
        shapes = {}
        for shape in definition['shapes']:
            sid = shape['shape_id']
            shapes[sid] = {}
            for name, (left, right) in PAIRS.items():
                ratios, gains, stability, identity_flags = [], [], [], []
                for process in processes:
                    row = process['rows'][sid]
                    pair = row['comparisons'][name]
                    if pair['status'] == 'not_measured':
                        ratios.append(None); gains.append(.03); stability.append(False); identity_flags.append(False)
                        continue
                    if not row['checks'][left]['passed'] or not row['checks'][right]['passed']:
                        raise ValueError('timing obtained for a failed correctness arm')
                    cals = [calibration(row['calibration'][arm]) for arm in (left, right)]
                    gains.append(max(c[0] for c in cals))
                    if pair.get('identity'):
                        if left == 'torch' or right == 'torch' or any(
                            definition['roles'][left][k] != definition['roles'][right][k] for k in ('files', 'plan')):
                            raise ValueError('invalid claimed source identity')
                        ratios.append(1.); stability.append(True); identity_flags.append(True)
                    else:
                        ratio, stable = measured(pair)
                        raw_pairs += 1
                        ratios.append(ratio); stability.append(stable and all(c[1] for c in cals)); identity_flags.append(False)
                complete = all(r is not None for r in ratios)
                spread = max(ratios) / min(ratios) - 1 if complete else None
                stability = [s and spread is not None and spread <= .1 for s in stability]
                identity = all(identity_flags)
                ratio = 1. if identity else geometric(ratios)
                state = verdict(ratios, gains, stability, identical=identity)
                expected = saved['shapes'][sid][name]
                if (ratio is None) != (expected['ratio'] is None) or (
                    ratio is not None and not math.isclose(ratio, expected['ratio'], rel_tol=1e-12)):
                    raise ValueError('summary ratio mismatch')
                if state != expected['verdict'] or all(stability) != expected['stable']:
                    raise ValueError('summary stability/verdict mismatch')
                shapes[sid][name] = {'ratio': ratio, 'verdict': state, 'stable': all(stability)}
        metrics = {}
        for name in PAIRS:
            gm = geometric([shapes[s['shape_id']][name]['ratio'] for s in definition['shapes']])
            expected = saved['metrics'][name]['complete_set_gm']
            if (gm is None) != (expected is None) or (gm is not None and not math.isclose(gm, expected, rel_tol=1e-12)):
                raise ValueError('complete-set GM differs from raw observations')
            metrics[name] = gm
        tasks[task] = {'window': window, 'metrics': metrics, 'shapes': shapes}
    return {'protocol_sha256': digest, 'unique_sources_verified': unique_sources,
            'direct_raw_pairs_recomputed': raw_pairs, 'summary_matches_raw': True, 'tasks': tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = recompute(args.directory)
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text)


if __name__ == '__main__':
    main()
