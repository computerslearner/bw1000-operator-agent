"""On-demand compact gfx936 algorithmic optimization pattern library.

Feeds ONLY the 1-2 matching high-signal pattern cards (<1 KB each) when the
agent queries `retrieve_algo_patterns`, preventing context bloat while supplying
concrete AMD/gfx936 (wave64, no AGPR, 32 LDS banks, v_mmac_f32_16x16x16f16)
algorithmic blueprints that go far beyond parameter tuning.
"""
from __future__ import annotations

from typing import Any

PATTERN_LIBRARY: dict[str, dict[str, Any]] = {
    "hip_primitives_header": {
        "tag": "hip_primitives_header",
        "operators": ["matmul", "reduce_sum", "softmax"],
        "when_to_use": "ALWAYS prefer `#include \"hip_primitives.cuh\"` (`using namespace hlk_gfx936;`) on strong baselines so verified 0%-conflict swizzles & 3-shuffle epilogues pass on 1st try!",
        "core_idea": (
            "Pre-verified zero-spill gfx936 device primitives in `hip_primitives.cuh` (ALWAYS call with explicit `hlk_gfx936::` prefix; do NOT write `using namespace hlk_gfx936;` to avoid colliding with N0's local `swizzle_cta` or `half4_t`!):\n"
            "  - `hlk_gfx936::a_lds_idx_bk32(r, k4)` -> flat 1D index into `half4_t A_lds[BM * 8]` (0.00% write+read BC, 0 padding!)\n"
            "  - `hlk_gfx936::a_lds_idx_bk64(r, k4)` -> flat 1D index into `half4_t A_lds[BM * 16]` (0.00% write+read BC!)\n"
            "  - `hlk_gfx936::b_swizzle_0bc(col)` -> col index into `half4_t B_lds[BK/4][BN]` (`col ^ ((col>>4)&7)`, 0.00% BC!)\n"
            "  - `hlk_gfx936::warp_shuffle_store_c_fp16<RM, RN>(acc, C, M, N, m_base, n_base, warp_m, warp_n, lane_r, lane_g)` (0 LDS, 0 sync, coalesced half4; drop-in surgical replacement for N0's C_epi!)\n"
            "  - `hlk_gfx936::warp_shuffle_store_w_fp32<RM, RN>(...)` + `hlk_gfx936::splitk_reduce_vec4_kernel<SPLIT_K>`"
        ),
        "gfx936_tips": [
            "PROVEN BW1000 LAW: `128x128x32` with 256 threads (`WM=2, WN=2, RM=4, RN=4`, `VGPR<=128`, `LDS=16 KiB` -> **2 blocks/CU**) + split-role 128-bit `uint4` loaders (`tid<128` loads A, `tid>=128` loads B) + single-buf `REG_PF` hits 0.00% LDS BC, 89.2% L2 hit, 155+ TF on 2048^3 (beats 512T 1-blk/CU 128x256 by +17%!).",
            "NEVER lambda-capture `uint4 pf[4]` inside a device lambda (causes 24 B scratch spill); pass `uint4 pf[4]` explicitly as a parameter!",
            "`__launch_bounds__(512)` on gfx936 caps VGPR at 128 (causing heavy spill if `acc` > 64 VGPRs). Use 256 threads for 2-blk/CU (`VGPR<=128`) or large `acc` (`VGPR<=210`).",
        ],
        "pitfalls": [
            "Keep `scratch_bytes == 0` and verify `occupancy.blocks_per_cu >= 2` when using 256-thread tiles.",
        ],
    },
    "split_k_gemm": {
        "tag": "split_k_gemm",
        "operators": ["matmul"],
        "when_to_use": "Output tile grid (M/BM)*(N/BN) << 80 CUs while K >= 512 (e.g. 64x1024x512 = only 8 blocks on 80 CUs -> 3-5x headroom).",
        "core_idea": (
            "Partition K into SPLIT_K slices (grid = (N/BN, M/BM, SPLIT_K) so total blocks >= 64..160). "
            "Stage 1: each block accumulates its K-slice [k_start, k_end) using v_mmac_f32_16x16x16f16 into FP32 workspace[split_id * M * N + gm * N + gn] "
            "(or directly atomicAdd(float) into zeroed FP32 buffer if M*N is small, e.g., 64*512=32K elements = 128 KB fits completely in L2!). "
            "Stage 2: single fast vectorized float4 -> half4 reduction kernel sums SPLIT_K slices into FP16 C (or casts atomic FP32 buffer to FP16 C)."
        ),
        "gfx936_tips": [
            "AMD gfx936 COHERENCE RULE: vL1D is NOT coherent across CUs on plain global loads after __threadfence()! ALWAYS use a 2-kernel design (Stage 1 writes workspace[SPLIT_K][M][N], Stage 2 sums across SPLIT_K -> FP16 C) because kernel boundaries automatically flush/invalidate vL1D across all 80 CUs!",
            "For small M*N (<= 65536 elements, e.g. 64x512=32768), FP32 workspace[SPLIT_K][M][N] fits inside L2 cache: Stage 2 merge takes only ~3-4 us and needs ZERO hipMemsetAsync!",
            "Cache workspace tensor in a static `torch::Tensor` (reallocate only if numel grows) to avoid per-call hipMalloc overhead.",
            "Choose SPLIT_K so K_per_split is a multiple of BK (e.g., K=1024, BK=32, SPLIT_K=8 -> 4 K-iters/block, grid=(8,1,8)=64 blocks; or BM=32,BN=64,SPLIT_K=8 -> 128 blocks; or BM=64,BN=32,SPLIT_K=8 -> 128 blocks!).",
        ],
        "pitfalls": [
            "Do NOT use single-launch cross-CU atomic arrival flags on AMD gfx9 without glc loads (stale vL1D causes silent numerical mismatch), and note DTK 25.04 HIP has NO `__ldcg()` builtin.",
            "Do NOT mix Split-K with a brand-new unproven epilogue shuffle in Generation 1: keep Stage 1's proven v_mmac + simple scalar FP32 write `W[(sk * M + gm) * N + gn] = acc[i][j][e]` FIRST until verified!",
        ],
    },
    "stream_k_persistent": {
        "tag": "stream_k_persistent",
        "operators": ["matmul"],
        "when_to_use": "Wave quantization leaves tail waves idle (e.g., 96 or 128 blocks on 80 CUs) or tall/wide shapes have imbalanced K work.",
        "core_idea": (
            "Launch exactly 80 or 160 persistent workgroups (= 1x or 2x CUs). Divide total (tiles_m * tiles_n * k_iters) MAC-iterations evenly across workgroups. "
            "Workgroups that finish a whole output tile write C directly; workgroups that span a partial tile accumulate FP32 partials into a tiny scratch buffer and synchronize via an atomic tile completion counter."
        ),
        "gfx936_tips": [
            "Zero second kernel launch overhead (1 launch total), ideal when M*N is small-to-medium.",
            "Keep persistent loop state in SGPRs (gfx936 has 104 SGPRs/wave) to avoid inflating VGPRs past 128.",
        ],
        "pitfalls": [
            "Atomic tile counter requires hipMemsetAsync or clean reset; verify no deadlock under non-preemptive workgroup scheduling.",
        ],
    },
    "lds_xor_swizzle_write_read": {
        "tag": "lds_xor_swizzle_write_read",
        "operators": ["matmul"],
        "when_to_use": "hipprof shows lds_bank_conflict_pct >= 5% (e.g., 13.7% on 128x256x32 from A_lds write side or C_epi 16-bit writes).",
        "core_idea": (
            "gfx936 has 32 LDS banks of 4 bytes (16 bank-pairs of 8-byte half4). "
            "For A_lds[BM][BK/4] (half4_t, BK=32 -> 8 half4/row = 64B): use 16B-aligned XOR swizzle `col_h4 ^ ((row & 7))`? "
            "Caution: uint4 writes touch 2 consecutive half4 (bits 1..2 of col_h4), so XORing `(row & 3) << 1` into `col_h4` preserves 16-byte alignment for `ds_write_b128` AND gives 0% read conflict when combined with row-phase separation, OR load A as 2x `half4_t` (uint2) with `k4_phys = k4 ^ (r & 7)` and pad row stride to 8+0 (if row%16 splits into 2 halves, use `k4 ^ (r & 7)` with 16-bank-pair stride: store `A_lds[BM/2][16]` or `A_lds[BM][8]` with `bank_pair = ((r*8) + (k4 ^ (r&7))) % 16`). "
            "Exact zero-conflict formula for 8-byte half4 elements in `[BM][16]` (i.e. BK=64 or 2 rows packed into 16 half4): `phys = k4 ^ (row & 7)` hits all 16 bank-pairs!"
        ),
        "gfx936_tips": [
            "For BK=32 (8 half4/row), pack 2 consecutive rows into 16 half4 (128B = exact 32 banks): `A_lds[BM/2][16]`, index `(r>>1)` and `col = ((r&1)*8 + k4) ^ (((r>>1)&7)*2)` -> 16-byte aligned for uint4 write AND 0% bank conflict on both write and read!",
            "Check `hipprof --pmc` `lds_bank_conflict_pct` directly after changing swizzle to verify drop toward 0%.",
        ],
        "pitfalls": [
            "Never break 8-byte alignment for `ds_read_b64` or 16-byte alignment for `ds_write_b128` (keep bit 0 = 0 when XORing half4 indices for uint4).",
        ],
    },
    "gfx9_mmac_pingpong_sched": {
        "tag": "gfx9_mmac_pingpong_sched",
        "operators": ["matmul"],
        "when_to_use": "Large aligned MMAC already has VGPR<=128, L1 stall<2%, L2 amp~1.0, yet trails torch.mm by >1.5x (e.g., 129 us vs 58.5 us on 2048^3).",
        "core_idea": (
            "1. Register-fragment double buffering (Ping-Pong): pre-load `a_frag[0][RM], b_frag[0][RN]` for `ki=0` from LDS, then while issuing `v_mmac` for `ki=0`, prefetch `a_frag[1][RM], b_frag[1][RN]` for `ki=1` from LDS so `ds_read_b64` latency is 100% hidden behind `v_mmac`.\n"
            "2. Interleave `v_mmac` with `ds_read_b64` and global prefetches using `__builtin_amdgcn_sched_barrier(0)` and `s_waitcnt` friendly loop ordering (avoid dumping all `ds_read` before all `v_mmac`).\n"
            "3. Global-to-register prefetch of next K-tile (`bk+1`) issued BEFORE the last `ki` step's `v_mmac` (not before `ki=0`!) so prefetch VGPRs are live for fewer cycles and overlap with the final 16 `v_mmac`s.\n"
            "4. Larger tile per wave or 2x4 -> 4x2 warp layout with 4x4 or 4x8 `acc` when VGPR allows (remember gfx936 has NO AGPR; stay <=128 VGPR for 8 waves/CU or intentionally use <=256 VGPR with 512 threads + high arithmetic intensity like MT256x256x16)."
        ),
        "gfx936_tips": [
            "With RM=4, RN=4: streaming `a_frag` (load 1 `a_frag`, issue 4 `v_mmac`s against `b_frag[0..3]`) uses 6 fewer VGPRs than holding all `a_frag[4]` live, freeing VGPR room for Ping-Pong `b_frag` or global prefetch while staying <=128 VGPR!",
            "Use `v_mmac` in checkerboard/serpentine `(i, j)` order so adjacent instructions have zero RAW dependency on the same `acc[i][j]` (4-cycle MFMA/MMAC accumulator forwarding latency).",
            "Unroll `K` loop by 2 or use 2 LDS buffers ONLY when LDS <= 32 KiB (2 blocks/CU) — e.g., `128x128x32` 2-buf = 33 KiB (1 blk/CU) vs `128x256x16` 2-buf = 26 KiB (2 blk/CU).",
        ],
        "pitfalls": [
            "Do NOT add `__launch_bounds__(T, 2)` blindly when VGPR > 128 — it forces LLVM to spill to scratch memory (private_segment_fixed_size > 0).",
            "Always check `isa_summary.registers.scratch_bytes == 0` after any scheduling change.",
        ],
    },
    "warp_shuffle_epilogue": {
        "tag": "warp_shuffle_epilogue",
        "operators": ["matmul"],
        "when_to_use": "ISA shows `NARROW_16B_LDS_WRITES` (64 scalar b16 writes in C_epi) or `SCALAR_16B_C_STORE`.",
        "core_idea": (
            "In `v_mmac_f32_16x16x16f16`, lane `lane_r = lane & 15`, `lane_g = lane >> 4` (0..3) holds 4 FP32 outputs at columns `lane_g + {0, 4, 8, 12}` of row `lane_r`. "
            "Exact 3-shuffle XOR transpose so lane `(lane_r, lane_g)` holds CONTIGUOUS cols `[lane_g*4 + 0..3]`:\n"
            "  float out[4];\n"
            "  out[lane_g]     = acc[lane_g];\n"
            "  out[lane_g ^ 1] = __shfl_xor(acc[lane_g ^ 1], 16, 64);\n"
            "  out[lane_g ^ 2] = __shfl_xor(acc[lane_g ^ 2], 32, 64);\n"
            "  out[lane_g ^ 3] = __shfl_xor(acc[lane_g ^ 3], 48, 64);\n"
            "Then pack `half4_t h4 = {static_cast<_Float16>(out[0]), static_cast<_Float16>(out[1]), static_cast<_Float16>(out[2]), static_cast<_Float16>(out[3])}` "
            "and write 1x 64-bit store directly to `C[gm * N + (wn_base + j * 16 + lane_g * 4)]` — ZERO LDS epilogue, ZERO `__syncthreads()`, ZERO `ds_write_b16`!"
        ),
        "gfx936_tips": [
            "Verify: for `lane_g=1`, `out[0]=__shfl_xor(src_g0.acc[1],16)=col 4`, `out[1]=self.acc[1]=col 5`, `out[2]=__shfl_xor(src_g2.acc[1],48)=col 6`, `out[3]=__shfl_xor(src_g3.acc[1],32)=col 7`! Works identically for all 4 `lane_g`!",
            "Eliminates ALL 8 epilogue `__syncthreads()` AND all 64 `ds_write_b16` instructions AND removes `C_epi` from LDS!",
        ],
        "pitfalls": [
            "DTK 25.04 HIP `__shfl_xor` ONLY accepts scalar `float`/`int` (NEVER pass `float4_t` directly); index `acc[i][j][lane_g ^ s]` or copy `float a[4] = {acc[i][j][0], ...}` first!",
            "Store column is `wn_base + j * 16 + lane_g * 4` (4 contiguous FP16 = 8-byte aligned `half4_t` store).",
        ],
    },
    "multirow_wave_mlp": {
        "tag": "multirow_wave_mlp",
        "operators": ["reduce_sum", "softmax", "rmsnorm", "layernorm"],
        "when_to_use": "Tall-narrow shapes (M >= 320, N <= 512) where 1-block-per-row launches thousands of 1-wave blocks.",
        "core_idea": (
            "Pack multiple rows per block (4-8 waves/block) and multiple rows per wave (2-4 rows/wave MLP). "
            "Issue all `ROWS_PER_WAVE` float4 loads back-to-back before the first `__shfl_xor` reduction; use sub-wave 32-lane butterfly (`xor 16..1`) when N <= 128."
        ),
        "gfx936_tips": [
            "Zero LDS, zero `__syncthreads()`, keeps VGPR < 40 (full 40 waves/CU occupancy).",
        ],
        "pitfalls": [
            "Guard `row < m` on both load and store; fall back to 16B alignment peeling when `n % 4 != 0`.",
        ],
    },
    "online_softmax_flash": {
        "tag": "online_softmax_flash",
        "operators": ["softmax", "attention"],
        "when_to_use": "Multi-pass Softmax / Attention reading X multiple times from HBM (2-10x memory-bound headroom).",
        "core_idea": (
            "Maintain running `(m_i, d_i)` in registers via online rescaling `m_new = max(m, x); d = d * exp(m - m_new) + exp(x - m_new)` "
            "combined with wave64 butterfly merge of `(m, d)` pairs, cutting HBM passes from 3 down to 1-2."
        ),
        "gfx936_tips": [
            "Keep intermediate values in FP32 registers; fuse exp + scale to avoid intermediate HBM writes.",
        ],
        "pitfalls": [
            "Handle `-inf` / empty lanes carefully (`m_init = -FLT_MAX, d_init = 0.0f`) to avoid `NaN` from `(-inf) - (-inf)`.",
        ],
    },
}


def retrieve_algo_patterns(
    *,
    tags: list[str] | None = None,
    operator_kind: str = "matmul",
    max_cards: int = 2,
) -> dict[str, Any]:
    """Return at most `max_cards` compact (<1 KB each) gfx936 algorithmic pattern cards."""
    op = str(operator_kind).lower()
    req_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
    cards: list[dict[str, Any]] = []
    seen: set[str] = set()

    for t in req_tags:
        if t in PATTERN_LIBRARY and t not in seen:
            cards.append(PATTERN_LIBRARY[t])
            seen.add(t)
        if len(cards) >= max_cards:
            break

    if not cards:
        for t, card in PATTERN_LIBRARY.items():
            if op in card.get("operators", []) and t not in seen:
                cards.append(card)
                seen.add(t)
            if len(cards) >= max_cards:
                break

    available = [t for t, c in PATTERN_LIBRARY.items() if op in c.get("operators", [])]
    return {
        "operator_kind": op,
        "returned_tags": [c["tag"] for c in cards],
        "available_tags": available,
        "cards": cards,
    }
