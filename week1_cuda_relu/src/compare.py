"""Compare CUDA baseline output with the PyTorch reference output."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    reference = json.loads(Path(args.reference).read_text(encoding='utf-8'))
    baseline = json.loads(Path(args.baseline).read_text(encoding='utf-8'))
    mismatches = []
    for expected_case, actual_case in zip(reference['cases'], baseline['cases']):
        if expected_case['n'] != actual_case['n']:
            mismatches.append({'n': expected_case['n'], 'reason': 'size mismatch'})
            continue
        if expected_case['input'] != actual_case['input']:
            mismatches.append({'n': expected_case['n'], 'reason': 'input mismatch'})
            continue
        if expected_case['expected'] != actual_case['output']:
            mismatches.append({'n': expected_case['n'], 'reason': 'output mismatch'})

    report = {
        'status': 'ok' if not mismatches else 'failed',
        'correct': not mismatches,
        'reference_kind': reference['kind'],
        'candidate_kind': baseline['kind'],
        'cases': len(reference['cases']),
        'mismatches': mismatches,
        'device': baseline['device'],
        'block': baseline['block'],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
