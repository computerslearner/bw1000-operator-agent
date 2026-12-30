"""Vectorized follow-up to the validated Qwen FP32 reduction policy."""
from __future__ import annotations

from pathlib import Path

from optimization.hip_multishape import (
    HIPLaunchSpec, HIPRegimeVariant, initialize_portfolio_from_generated_hip, partition_task_shapes,
)
from scripts.confirm_qwen_stability import reconstruct, route
from scripts.run_qwen_reduction import EVIDENCE, PREVIOUS, repair_proposals
from scripts.run_qwen_repair import TASK, input_case
from scripts.run_qwen_stability import ROOT, SPEC, digest, import_bundle, read, require

WAVE_ID = "d7a14d1e05b6694a5d3daae718e2f30b2eca6fa00ec38409f07d319df2e691d6"
HISTORY_ID = "1d004b023a50e84cdec6fea8773f3c27aa23bd101a5defc1137865c979144982"
TARGETS = ("balanced_aligned", "irregular_row_tail", "tall_narrow", "wide_aligned")

VECTOR = r"""
extern "C" __global__ void @SYMBOL@(const __half* __restrict__ x, float* __restrict__ output) {
    constexpr int TPR = @THREADS@, RPB = 256 / TPR;
    constexpr int N = HIP_DIM_N, WAVES = TPR / 64;
    const int tid = threadIdx.x;
    const int row = blockIdx.x * RPB + tid / TPR;
    const int lane = tid % TPR;
    // For RPB>1 each complete wave owns one row; the other case has one
    // row per block. No block barrier is reachable after a partial exit.
    if (row >= HIP_DIM_M) return;
    const __half* p = x + (size_t)row * N;
    float u = 0.0f, v = 0.0f, w = 0.0f, z = 0.0f;
    if (hlk_is_aligned16(p)) {
        #pragma unroll 4
        for (int j = lane; j < N / 8; j += TPR) {
            uint4 raw = reinterpret_cast<const uint4*>(p)[j];
            const __half2* h = reinterpret_cast<const __half2*>(&raw);
            float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
            float2 c = __half22float2(h[2]), d = __half22float2(h[3]);
            u += a.x + a.y;
            v += b.x + b.y;
            w += c.x + c.y;
            z += d.x + d.y;
        }
        int tail = (N / 8) * 8 + lane;
        if (tail < N) u += hlk_f16_to_f32(p[tail]);
    } else {
        #pragma unroll 4
        for (int j = lane; j < N; j += TPR)
            u += hlk_f16_to_f32(p[j]);
    }
    float hi = (u + v) + (w + z);
    float lo = 0.0f;
    #pragma unroll
    for (int dist = 32; dist; dist >>= 1) {
        float b = __shfl_xor(hi, dist, 64);
        float s = hi + b;
        // Carry low bits when one lane may process more than one packed vector.
        if constexpr (N > 8 * TPR) {
            float r = s - hi;
            lo = (lo + __shfl_xor(lo, dist, 64)) + ((hi - (s - r)) + (b - r));
        }
        hi = s;
    }
    if constexpr (WAVES == 1) {
        if (lane == 0) output[row] = hi + lo;
    } else {
        __shared__ float2 pairs[WAVES];
        if ((lane & 63) == 0) pairs[lane / 64] = make_float2(hi, lo);
        __syncthreads();
        if (lane == 0) {
            float2 pair = pairs[0];
            #pragma unroll
            for (int i = 1; i < WAVES; ++i) {
                float2 q = pairs[i];
                float s = pair.x + q.x;
                float r = s - pair.x;
                pair.y += q.y + ((pair.x - (s - r)) + (q.x - r));
                pair.x = s;
            }
            output[row] = pair.x + pair.y;
        }
    }
}
"""


def vector(rid, threads):
    require(rid in TARGETS and threads in (64, 256), "invalid vector plan")
    symbol = f"qw_vec{threads}_{rid}"
    src = VECTOR.replace("@SYMBOL@", symbol).replace("@THREADS@", str(threads))
    launch = HIPLaunchSpec(symbol, (256, 1, 1), (f"ceildiv(M, {256 // threads})", 1, 1))
    return HIPRegimeVariant(rid, src, launch, f"fp32_vector_pair_{threads}")


def reduction_plan(engine, rows):
    p = ROOT.parent / "runs/reduce" / TASK
    require(read(p / "decision.json")["model_choice_validated"] is True and
            read(p / "policy.json")["choice"] == "wave_pair", "unverified strategy")
    require(all(digest(PREVIOUS.parent / f) == h for f, h in EVIDENCE.items()), "attribution drift")
    source, attempts, origin = input_case()
    data = [read(PREVIOUS.parent / rel) for rel in EVIDENCE]
    v = repair_proposals(source, attempts, *data, origin)["wave_pair"]
    parent = initialize_portfolio_from_generated_hip(TASK, engine.abi, v, shape_spec=SPEC)
    require(engine.register_portfolio(parent) == read(p / "main.json")["wave_pair"]["id"] == WAVE_ID,
            "unmatched parent")
    entry = import_bundle(TASK, "history", engine.store)
    require(entry["id"] == HISTORY_ID, "different history")
    history = reconstruct(TASK, entry, engine.store)
    groups = partition_task_shapes(TASK, rows)
    targets = {k: groups[k] for k in TARGETS}
    for rid, group in targets.items():
        require(all(route(history, r).regime_id == rid for r in group), "inconsistent historical mapping")
        code = history.variants[rid].hip_source
        require("USE_FP64 = 0;" in code and "USE_BLOCK_F64 = 0;" in code, "non-FP32 history")
    return parent, targets, {
        "history": {k: history.variants[k] for k in targets},
        "packed": {k: vector(k, 64) for k in targets},
        "wide256": {"wide_aligned": vector("wide_aligned", 256)},
    }, ()
