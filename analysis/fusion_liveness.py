"""Source-level fusion costs and live temporary storage estimates."""
from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Buffer:
    name: str
    layer: str
    size: int
    produced: int
    last_use: int


def peak_live(buffers):
    peaks = {}
    for layer in {buffer.layer for buffer in buffers}:
        regions = [buffer for buffer in buffers if buffer.layer == layer]
        stages = {region.produced for region in regions}
        peaks[layer] = max(sum(region.size for region in regions
                               if region.produced <= stage <= region.last_use)
                           for stage in stages)
    return peaks


def features(task, shape, strategy, *, tile, threads):
    m, n = shape[:2]
    padded = max(threads, 1 << (n - 1).bit_length())
    elements = m * n
    if task == "residual_rmsnorm_v1":
        read_write = {"retain": 8, "recompute": 12, "writeback": 12}[strategy] * elements
        launches = 2 if strategy == "writeback" else 1
        regions = [Buffer("square", "fragment_logical", padded * 4, 1, 2)]
        if strategy == "retain":
            regions.append(Buffer("U", "fragment_logical", padded * 2, 1, 3))
        elif strategy == "writeback":
            regions.extend([Buffer("U", "global_temporary", elements * 2, 0, 2),
                            Buffer("U-float", "fragment_logical", padded * 4, 1, 3)])
        tail = m * (padded - n)
    else:
        tm, tn, tk = tile
        k = shape[2]
        tiles_m, tiles_n = ceil(m / tm), ceil(n / tn)
        read_write = 2 * (tiles_n * m * k + tiles_m * n * k + elements * 2)
        launches = {"full": 1, "partial": 2, "separate": 3}[strategy]
        read_write += (launches - 1) * elements * 4
        regions = [Buffer("A/B", "shared_logical", 2 * tk * (tm + tn), 0, 1),
                   Buffer("C-accumulator", "fragment_logical", tm * tn * 4, 0, 2)]
        for i in range(launches - 1):
            regions.append(Buffer(f"intermediate-{i}", "global_temporary", elements * 2, i, i + 1))
        tail = tiles_m * tiles_n * ceil(k / tk) * tm * tn * tk - m * n * k
    return {"scope": "source_logical_estimate", "read_write_bytes": read_write,
            "kernel_launches": launches, "padded_elements": tail, "peak_bytes": peak_live(regions),
            "buffers": [vars(buffer) for buffer in regions]}


def plan_features(task, shape, plan):
    return features(task, shape, plan["strategy"], tile=plan["tile"], threads=plan["threads"])
