"""CPU arithmetic sensitivity study. No candidate import, device operation or timing."""
from pathlib import Path
import argparse
import hashlib

from optimization.reduce_width import PANELS
from runner.process import save


def tree(values):
    """Pair adjacent leaves without dropping an unmatched last node."""
    while len(values) > 1:
        paired = [a+b for a, b in zip(values[::2], values[1::2])]
        values = paired + (values[-1:] if len(values) % 2 else [])
    return values[0]


def reduce_order(x, order, compensate):
    """Only compute lane zero's ancestors in the XOR 64,32,...,1 graph."""
    m, n = x.shape
    if n % 2048 or order not in ("serial", "pairs", "tree"):
        raise ValueError("expected a complete pair of 1024-element tiles")
    tiles = list(x.float().reshape(m, n//1024, 128, 8).unbind(1))
    if order == "pairs":
        tiles = [a+b for a, b in zip(tiles[::2], tiles[1::2])]
    local = tree(tiles) if order == "tree" else sum(tiles[1:], tiles[0])
    partial = sum(local[:, :, i] for i in range(8))
    value = partial[:, :64] + partial[:, 64:]
    error = value.new_zeros(value.shape)
    for distance in (32, 16, 8, 4, 2, 1):
        a, b = value[:, :distance], value[:, distance:]
        value = a+b
        if compensate:
            z = value-a
            residual = (a-(value-z)) + (b-z)
            error = (error[:, :distance]+error[:, distance:]) + residual
    return (value+error if compensate else value)[:, 0]


def full_compensation(x):
    """CPU simulation of FP32 TwoSum at every level, including local partials."""
    value = x.float()
    error = value.new_zeros(value.shape)
    while value.shape[1] > 1:
        a, b = value[:, 0::2], value[:, 1::2]
        width = b.shape[1]
        unmatched = a[:, width:]
        a = a[:, :width]
        result = a+b
        z = result-a
        lost = (a-(result-z))+(b-z)
        residual = (error[:, :2*width:2]+error[:, 1::2])+lost
        if unmatched.shape[1]:
            import torch
            result = torch.cat((result, unmatched), 1)
            residual = torch.cat((residual, error[:, -1:]), 1)
        value, error = result, residual
    return (value+error)[:, 0]


def diagnose(x):
    import torch
    cpu = x.sum(-1, dtype=torch.float32)
    exact = x.sum(-1, dtype=torch.float64)
    outcomes = {}
    for order in ("serial", "pairs", "tree"):
        for compensate in (False, True):
            value = reduce_order(x, order, compensate)
            bad = (~torch.isclose(value, cpu, rtol=1e-6, atol=1e-5)).nonzero().flatten()
            witness = None
            if bad.numel():
                i = int(bad[0])
                witness = dict(row=i, simulated=value[i].item(), cpu32=cpu[i].item(), fp64=exact[i].item())
            outcomes[order + ("+TwoSum" if compensate else "")] = dict(
                bad=bad.numel(), witness=witness, max_abs_vs_fp64=float((value.double()-exact).abs().max()))
    def failures(value, reference):
        return ~torch.isclose(value.double(), reference.double(), rtol=1e-6, atol=1e-5)
    full = full_compensation(x)
    diff = failures(full, cpu)
    ref_bad = failures(cpu, exact)
    full_bad = failures(full, exact)
    attribution = dict(rows=x.shape[0], cpu32_vs_fp64=int(ref_bad.sum()),
                       full_vs_fp64=int(full_bad.sum()), full_vs_cpu32=int(diff.sum()),
                       full_matches_fp64_only=int((diff & ref_bad & ~full_bad).sum()),
                       full_max_abs_vs_fp64=float((full.double()-exact).abs().max()))
    return dict(input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(), outcomes=outcomes,
                attribution=attribution)


def study(folder):
    import torch
    torch.set_num_threads(1)
    folder.mkdir(parents=True)
    records = {}
    for m, n in PANELS["dev"]:
        if n < 4096 or n % 2048:
            continue
        for pattern, seed in (("random_91001", 91001), ("random_91002", 91002),
                              ("timing", 60712), ("cancel", 60711), ("mixed", 60711)):
            source = (torch.rand((m, n), generator=torch.Generator().manual_seed(seed))*2-1).half()
            if pattern == "cancel":
                source[:, n//2:] = -source[:, :n//2]
                source[:, -1] += .001
            if pattern == "mixed":
                source[:, ::3] *= 2048
                source[:, 1::3] /= 2048
            records[f"{m}x{n}/{pattern}"] = diagnose(source)
    save(folder/"result.json", dict(scope="CPU arithmetic simulation only", torch=str(torch.__version__),
                                   records=records, formal_performance_eligible=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    study(cli.parse_args().folder)
