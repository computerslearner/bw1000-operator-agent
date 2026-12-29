"""One deterministic engineering control on archived Qwen gd1. No model requests."""
import argparse
from pathlib import Path

from scripts.run_qwen_repair import TASK, input_case, validate
from scripts.run_qwen_stability import check_scan, digest, engine_for, require, save

REDUCE = """
    // Retain the residual of each FP32 pairwise sum across the block.
    extern __shared__ float smem[];
    smem[tid] = local_sum;
    smem[tid + block_size] = -local_comp;
    __syncthreads();
    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            float a = smem[tid], b = smem[tid + stride];
            float s = a + b;
            float z = s - a;
            float residual = (a - (s - z)) + (b - z);
            smem[tid] = s;
            smem[tid + block_size] += smem[tid + stride + block_size] + residual;
        }
        __syncthreads();
    }
    if (tid == 0) output[row] = smem[0] + smem[block_size];
}
"""


def patch(source):
    head, marker, tail = source["hip_source"].partition("// Shared memory for block reduction")
    require(source["block_x"] == 256 and marker and "hlk_block_sum_f32(local_sum, smem)" in tail
            and "hlk_kahan_add_f32(local_sum, local_comp, val)" in head, "different kernel")
    return {**source, "hip_source": head.rstrip() + "\n" + REDUCE,
            "shared_bytes_expr": "256 * 8"}


def run(out):
    source, _, origin = input_case()
    engine, rows = engine_for(TASK, out)
    candidate = patch(source)
    require(set(candidate) == set(source), "invalid schema")
    result = validate(engine, rows, candidate, out / "evaluation")
    save(out / "result.json", {"origin": origin, "script_sha256": digest(Path(__file__)),
         "formal_performance_eligible": False, "model_requests": 0, "result": result})
    print(result["stage"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    directory = parser.parse_args().out.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    try:
        run(directory)
    finally:
        check_scan(directory)
