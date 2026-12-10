"""Week 1 PyTorch reference for the fixed CUDA ReLU experiment."""

import argparse
import json
from pathlib import Path

import torch


SIZES = (31, 32, 33, 1000, 1003)


def make_input(n: int, device: torch.device) -> torch.Tensor:
    """Build the deterministic FP32 input shared with the CUDA baseline."""
    return torch.tensor(
        [float(i % 11 - 5) for i in range(n)],
        dtype=torch.float32,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the fixed Week 1 run')
        torch.cuda.set_device(0)

    cases = []
    for n in SIZES:
        x = make_input(n, device)
        before = x.clone()
        y = torch.relu(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        assert torch.equal(x, before), 'reference modified its input'
        cases.append({
            'n': n,
            'input': x.cpu().tolist(),
            'expected': y.cpu().tolist(),
        })

    report = {
        'kind': 'pytorch_reference',
        'device': str(device),
        'dtype': 'float32',
        'sizes': list(SIZES),
        'cases': cases,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'status': 'ok', 'kind': report['kind'], 'cases': len(cases), 'output': str(output)}))


if __name__ == '__main__':
    main()
