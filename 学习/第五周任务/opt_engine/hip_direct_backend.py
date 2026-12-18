"""Native HIP C++ zero-wrapper backend for BW1000 (gfx936).

Eliminates two bottlenecks observed in TileLang-Hygon 0.1.12:
1. Compiler vectorization gap (e.g., global_vec_loads=0 on FP32 ReduceSum).
2. Host-side Python wrapper overhead (~1.8-2.2 us on <15 us short kernels).

Compiles verified HIP C++ kernels via `torch.utils.cpp_extension.load_inline`
into cached native PyTorch bindings with zero Python dispatch overhead per call.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Mapping

VALID_HIP_REDUCE_THREADS = (64, 128, 256, 512, 1024)


def validate_hip_reduce_cfg(cfg: Mapping[str, Any], label: str = "cfg") -> dict[str, Any]:
    """Validate and normalize a HIP-Direct FP32 ReduceSum configuration."""
    threads = int(cfg.get("threads", 256))
    if threads not in VALID_HIP_REDUCE_THREADS:
        raise ValueError(f"{label} threads={threads} must be in {VALID_HIP_REDUCE_THREADS}")
    unroll_vec4 = int(cfg.get("unroll_vec4", 1))
    if unroll_vec4 not in (1, 2, 4):
        raise ValueError(f"{label} unroll_vec4={unroll_vec4} must be in (1, 2, 4)")
    lanes_per_row = int(cfg.get("lanes_per_row", 64))
    if lanes_per_row not in (32, 64):
        raise ValueError(f"{label} lanes_per_row={lanes_per_row} must be in (32, 64)")
    rows_per_wave = int(cfg.get("rows_per_wave", 1))
    if rows_per_wave not in (1, 2, 4, 8):
        raise ValueError(f"{label} rows_per_wave={rows_per_wave} must be in (1, 2, 4, 8)")
    return {
        "threads": threads,
        "unroll_vec4": unroll_vec4,
        "use_vec4": bool(cfg.get("use_vec4", True)),
        "lanes_per_row": lanes_per_row,
        "rows_per_wave": rows_per_wave,
    }


def generate_hip_reduce_source(
    *,
    low_m_short_cfg: Mapping[str, Any],
    low_m_long_cfg: Mapping[str, Any],
    high_m_short_cfg: Mapping[str, Any],
    high_m_long_cfg: Mapping[str, Any],
    short_col_cfg: Mapping[str, Any] | None = None,
    tall_short_col_cfg: Mapping[str, Any] | None = None,
    cu_threshold_rows: int = 80,
    short_col_threshold: int = 512,
    long_col_threshold: int = 8192,
) -> str:
    """Generate native HIP C++ source for FP32 row-wise ReduceSum on gfx936.

    Key hardware features:
    - 16-byte alignment peeling per row so EVERY row (even when n=4097/16387 makes
      row 1,2,3 start at non-16B-aligned addresses) executes legal 128-bit
      `float4` global loads across the bulk of the row, plus scalar tail guard.
    - Hardware wave64 `__shfl_xor` reduction: ZERO LDS & ZERO `__syncthreads()`
      for single-wave and multi-row-per-block regimes.
    - Multi-row-per-block + multi-row-per-wave MLP path for tall-narrow matrices
      (m >= 4*CU, n <= short_col_threshold), eliminating 1-wave workgroup launch
      overhead and achieving 100% sub-wave (32-lane) or full-wave (64-lane) utilization.
    - Pure C++ shape dispatch inside the bound entry point (zero Python wrapper overhead).
    """
    c_sc = validate_hip_reduce_cfg(short_col_cfg or {"threads": 64, "unroll_vec4": 1, "use_vec4": True}, "short_col_cfg")
    c_mr = validate_hip_reduce_cfg(
        tall_short_col_cfg or {"threads": 256, "unroll_vec4": 1, "use_vec4": True, "lanes_per_row": 64, "rows_per_wave": 4},
        "tall_short_col_cfg",
    )
    c_ls = validate_hip_reduce_cfg(low_m_short_cfg, "low_m_short_cfg")
    c_ll = validate_hip_reduce_cfg(low_m_long_cfg, "low_m_long_cfg")
    c_hs = validate_hip_reduce_cfg(high_m_short_cfg, "high_m_short_cfg")
    c_hl = validate_hip_reduce_cfg(high_m_long_cfg, "high_m_long_cfg")

    return f'''#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace {{

__device__ __forceinline__ float wave64_reduce_sum(float val) {{
    val += __shfl_xor(val, 32, 64);
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}}

template <int LANES>
__device__ __forceinline__ float wave64_sub_reduce_sum(float val) {{
    if constexpr (LANES >= 64) {{
        val += __shfl_xor(val, 32, 64);
    }}
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 8, 64);
    val += __shfl_xor(val, 4, 64);
    val += __shfl_xor(val, 2, 64);
    val += __shfl_xor(val, 1, 64);
    return val;
}}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_multirow_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {{
    constexpr int SLOTS_PER_BLOCK = BLOCK_THREADS / LANES_PER_ROW;
    constexpr int ROWS_PER_BLOCK = SLOTS_PER_BLOCK * ROWS_PER_WAVE;

    const int tid = static_cast<int>(threadIdx.x);
    const int slot = tid / LANES_PER_ROW;
    const int lane = tid & (LANES_PER_ROW - 1);
    const int64_t row_base = static_cast<int64_t>(blockIdx.x) * ROWS_PER_BLOCK + static_cast<int64_t>(slot) * ROWS_PER_WAVE;
    if (row_base >= m) return;

    const bool fast_aligned =
        USE_VEC4 &&
        ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u) &&
        ((n & 3) == 0) &&
        (n <= static_cast<int64_t>(LANES_PER_ROW) * 4);

    if (fast_aligned) {{
        const int64_t vec_n = n >> 2;
        const bool active_lane = (lane < vec_n);
        float4 prefetched[ROWS_PER_WAVE];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {{
            const int64_t row = row_base + r;
            if (active_lane && row < m) {{
                const float4* __restrict__ vptr = reinterpret_cast<const float4*>(X + row * n);
                prefetched[r] = vptr[lane];
            }} else {{
                prefetched[r] = float4{{0.0f, 0.0f, 0.0f, 0.0f}};
            }}
        }}
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WAVE; ++r) {{
            const int64_t row = row_base + r;
            if (row < m) {{
                const float4 v = prefetched[r];
                float sum = (v.x + v.y) + (v.z + v.w);
                sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
                if (lane == 0) {{
                    Y[row] = sum;
                }}
            }}
        }}
        return;
    }}

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WAVE; ++r) {{
        const int64_t row = row_base + r;
        if (row >= m) break;
        const float* __restrict__ row_ptr = X + row * n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        if constexpr (USE_VEC4) {{
            const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
            const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
            const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
            const int64_t safe_lead = (lead < n) ? lead : n;
            if (lane < safe_lead) {{
                acc0 += row_ptr[lane];
            }}
            const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
            const int64_t rem = n - safe_lead;
            const int64_t vec_count = rem >> 2;
            const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);
            for (int64_t i = lane; i < vec_count; i += LANES_PER_ROW) {{
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }}
            const int64_t tail_start = safe_lead + (vec_count << 2);
            const int64_t tail_idx = tail_start + lane;
            if (tail_idx < n) {{
                acc0 += row_ptr[tail_idx];
            }}
        }} else {{
            for (int64_t col = lane; col < n; col += LANES_PER_ROW) {{
                acc0 += row_ptr[col];
            }}
        }}
        float sum = (acc0 + acc1) + (acc2 + acc3);
        sum = wave64_sub_reduce_sum<LANES_PER_ROW>(sum);
        if (lane == 0) {{
            Y[row] = sum;
        }}
    }}
}}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
__global__ __launch_bounds__(BLOCK_THREADS)
void hip_reduce_sum_fp32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t m,
    int64_t n
) {{
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= m) return;

    const float* __restrict__ row_ptr = X + row * n;
    const int tid = static_cast<int>(threadIdx.x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if constexpr (USE_VEC4) {{
        // Peel leading scalar elements until 16-byte aligned for legal float4 loads
        const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);
        const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);
        const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);
        const int64_t safe_lead = (lead < n) ? lead : n;

        if (tid < safe_lead) {{
            acc0 += row_ptr[tid];
        }}

        const float* __restrict__ aligned_ptr = row_ptr + safe_lead;
        const int64_t rem = n - safe_lead;
        const int64_t vec_count = rem >> 2;
        const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);

        if constexpr (UNROLL_VEC4 == 1) {{
            for (int64_t i = tid; i < vec_count; i += BLOCK_THREADS) {{
                const float4 v = vec_ptr[i];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }}
        }} else {{
            const int64_t stride = static_cast<int64_t>(BLOCK_THREADS) * UNROLL_VEC4;
            int64_t base = tid;
            const int64_t limit = vec_count - (stride - BLOCK_THREADS);
            for (; base < limit; base += stride) {{
                #pragma unroll
                for (int u = 0; u < UNROLL_VEC4; ++u) {{
                    const float4 v = vec_ptr[base + static_cast<int64_t>(u) * BLOCK_THREADS];
                    acc0 += v.x;
                    acc1 += v.y;
                    acc2 += v.z;
                    acc3 += v.w;
                }}
            }}
            for (; base < vec_count; base += BLOCK_THREADS) {{
                const float4 v = vec_ptr[base];
                acc0 += v.x;
                acc1 += v.y;
                acc2 += v.z;
                acc3 += v.w;
            }}
        }}

        const int64_t tail_start = safe_lead + (vec_count << 2);
        const int64_t tail_idx = tail_start + tid;
        if (tail_idx < n) {{
            acc0 += row_ptr[tail_idx];
        }}
    }} else {{
        for (int64_t col = tid; col < n; col += BLOCK_THREADS) {{
            acc0 += row_ptr[col];
        }}
    }}

    float sum = (acc0 + acc1) + (acc2 + acc3);
    sum = wave64_reduce_sum(sum);

    if constexpr (BLOCK_THREADS <= 64) {{
        if (tid == 0) {{
            Y[row] = sum;
        }}
    }} else {{
        constexpr int NUM_WAVES = BLOCK_THREADS / 64;
        __shared__ float smem[NUM_WAVES];
        const int lane = tid & 63;
        const int wid = tid >> 6;
        if (lane == 0) {{
            smem[wid] = sum;
        }}
        __syncthreads();
        if (wid == 0) {{
            float wval = (lane < NUM_WAVES) ? smem[lane] : 0.0f;
            wval = wave64_reduce_sum(wval);
            if (lane == 0) {{
                Y[row] = wval;
            }}
        }}
    }}
}}

template <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>
inline void launch_cfg(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {{
    dim3 grid(static_cast<unsigned int>(m));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_kernel<BLOCK_THREADS, UNROLL_VEC4, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}}

template <int BLOCK_THREADS, int LANES_PER_ROW, int ROWS_PER_WAVE, bool USE_VEC4>
inline void launch_multirow(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {{
    constexpr int ROWS_PER_BLOCK = (BLOCK_THREADS / LANES_PER_ROW) * ROWS_PER_WAVE;
    const int64_t blocks = (m + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    dim3 grid(static_cast<unsigned int>(blocks));
    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));
    hipLaunchKernelGGL(
        (hip_reduce_sum_fp32_multirow_kernel<BLOCK_THREADS, LANES_PER_ROW, ROWS_PER_WAVE, USE_VEC4>),
        grid, block, 0, stream, x_ptr, y_ptr, m, n
    );
}}

}}  // namespace

void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y) {{
    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA/HCU tensors");
    TORCH_CHECK(X.scalar_type() == torch::kFloat32 && Y.scalar_type() == torch::kFloat32, "FP32 required");
    TORCH_CHECK(X.is_contiguous() && Y.is_contiguous(), "Contiguous tensors required");
    const int64_t m = X.size(0);
    const int64_t n = X.size(1);
    const float* x_ptr = X.data_ptr<float>();
    float* y_ptr = Y.data_ptr<float>();
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    if (n <= {int(short_col_threshold)}) {{
        constexpr int SUBWAVE_ROWS_PER_BLOCK = (256 / 32) * 2;
        constexpr int WAVE_ROWS_PER_BLOCK = ({c_mr["threads"]} / {c_mr["lanes_per_row"]}) * {c_mr["rows_per_wave"]};
        if (n <= 128 && m >= static_cast<int64_t>({int(cu_threshold_rows)}) * SUBWAVE_ROWS_PER_BLOCK) {{
            launch_multirow<256, 32, 2, true>(x_ptr, y_ptr, m, n, stream);
        }} else if (m >= static_cast<int64_t>({int(cu_threshold_rows)}) * WAVE_ROWS_PER_BLOCK) {{
            launch_multirow<{c_mr["threads"]}, {c_mr["lanes_per_row"]}, {c_mr["rows_per_wave"]}, {str(c_mr["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }} else {{
            launch_cfg<{c_sc["threads"]}, {c_sc["unroll_vec4"]}, {str(c_sc["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }}
    }} else if (m < {int(cu_threshold_rows)}) {{
        if (n >= {int(long_col_threshold)}) {{
            launch_cfg<{c_ll["threads"]}, {c_ll["unroll_vec4"]}, {str(c_ll["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }} else {{
            launch_cfg<{c_ls["threads"]}, {c_ls["unroll_vec4"]}, {str(c_ls["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }}
    }} else {{
        if (n >= {int(long_col_threshold)}) {{
            launch_cfg<{c_hl["threads"]}, {c_hl["unroll_vec4"]}, {str(c_hl["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }} else {{
            launch_cfg<{c_hs["threads"]}, {c_hs["unroll_vec4"]}, {str(c_hs["use_vec4"]).lower()}>(x_ptr, y_ptr, m, n, stream);
        }}
    }}
}}
'''


def _detect_hcu_arch() -> str:
    import torch

    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    return arch


def build_hip_reduce_module(
    *,
    low_m_short_cfg: Mapping[str, Any],
    low_m_long_cfg: Mapping[str, Any],
    high_m_short_cfg: Mapping[str, Any],
    high_m_long_cfg: Mapping[str, Any],
    short_col_cfg: Mapping[str, Any] | None = None,
    tall_short_col_cfg: Mapping[str, Any] | None = None,
    cu_threshold_rows: int = 80,
    short_col_threshold: int = 512,
    long_col_threshold: int = 8192,
    build_dir: str | Path | None = None,
):
    """Compile and load a zero-wrapper native HIP ReduceSum PyTorch extension."""
    from torch.utils.cpp_extension import load_inline

    arch = _detect_hcu_arch()
    cuda_src = generate_hip_reduce_source(
        low_m_short_cfg=low_m_short_cfg,
        low_m_long_cfg=low_m_long_cfg,
        high_m_short_cfg=high_m_short_cfg,
        high_m_long_cfg=high_m_long_cfg,
        short_col_cfg=short_col_cfg,
        tall_short_col_cfg=tall_short_col_cfg,
        cu_threshold_rows=cu_threshold_rows,
        short_col_threshold=short_col_threshold,
        long_col_threshold=long_col_threshold,
    )
    h = hashlib.sha256(f"{arch}:{cuda_src}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_reduce_sum_fp32_{h}"
    if build_dir is not None:
        bdir = Path(build_dir) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    else:
        bdir_str = None

    cpp_decl = "void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y);"
    mod = load_inline(
        name=ext_name,
        cpp_sources=cpp_decl,
        cuda_sources=cuda_src,
        functions=["hip_reduce_sum_fp32"],
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        build_directory=bdir_str,
        verbose=False,
    )
    return mod.hip_reduce_sum_fp32, cuda_src


def compose_hip_reduce_module_source(
    *,
    low_m_short_cfg: Mapping[str, Any],
    low_m_long_cfg: Mapping[str, Any],
    high_m_short_cfg: Mapping[str, Any],
    high_m_long_cfg: Mapping[str, Any],
    short_col_cfg: Mapping[str, Any] | None = None,
    tall_short_col_cfg: Mapping[str, Any] | None = None,
    cu_threshold_rows: int = 80,
    short_col_threshold: int = 512,
    long_col_threshold: int = 8192,
) -> str:
    """Emit a standalone zero-wrapper candidate.py module backed by native HIP C++."""
    hip_src = generate_hip_reduce_source(
        low_m_short_cfg=low_m_short_cfg,
        low_m_long_cfg=low_m_long_cfg,
        high_m_short_cfg=high_m_short_cfg,
        high_m_long_cfg=high_m_long_cfg,
        short_col_cfg=short_col_cfg,
        tall_short_col_cfg=tall_short_col_cfg,
        cu_threshold_rows=cu_threshold_rows,
        short_col_threshold=short_col_threshold,
        long_col_threshold=long_col_threshold,
    )
    return f'''"""Auto-composed zero-wrapper HIP-Direct FP32 ReduceSum kernel (BW1000 gfx936).

Uses 16-byte alignment peeling + 128-bit float4 global vector loads + wave64
__shfl_xor hardware reduction with pure C++ shape dispatch (zero Python wrapper).
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

HIP_SOURCE = {hip_src!r}

_COMPILED_CACHE = {{}}


def build(m, n, *, block=256, threads=128):
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    if arch in _COMPILED_CACHE:
        return _COMPILED_CACHE[arch]
    h = hashlib.sha256(f"{{arch}}:{{HIP_SOURCE}}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_reduce_sum_fp32_{{h}}"
    cache_root = os.environ.get("HLK_HIP_CACHE_DIR")
    bdir_str = None
    if cache_root:
        bdir = Path(cache_root) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y);",
        cuda_sources=HIP_SOURCE,
        functions=["hip_reduce_sum_fp32"],
        extra_cuda_cflags=["-O3", f"--offload-arch={{arch}}"],
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_reduce_sum_fp32
    _COMPILED_CACHE[arch] = fn
    return fn
'''


def validate_hip_mmac_cfg(cfg: Mapping[str, Any], label: str = "cfg") -> dict[str, Any]:
    """Validate and normalize a HIP-Direct FP16->FP32->FP16 MMAC config."""
    bm = int(cfg.get("tile_m", 128))
    bn = int(cfg.get("tile_n", 128))
    bk = int(cfg.get("tile_k", 32))
    wm = int(cfg.get("warps_m", 2))
    wn = int(cfg.get("warps_n", 2))
    panel = int(cfg.get("panel_size", 8))
    prefetch = bool(cfg.get("reg_prefetch", True))
    if bm not in (64, 128, 256) or bn not in (64, 128, 256) or bk not in (16, 32, 64):
        raise ValueError(f"{label} unsupported tile ({bm}, {bn}, {bk})")
    if bm % (wm * 16) != 0 or bn % (wn * 16) != 0:
        raise ValueError(f"{label} tile ({bm}, {bn}) not divisible by warp grid ({wm}x16, {wn}x16)")
    threads = wm * wn * 64
    if threads > 1024:
        raise ValueError(f"{label} threads={threads} exceeds 1024")
    # Double-buffer LDS check: A_lds[2][BM][BK+8] + B_lds[2][BK][BN+8] when reg_prefetch=True (double_buf)
    # Single-buffer LDS (A_lds[BM][BK/4 + 1] + B_lds[BK/4][BN]) shared via union with C_epi[WM*16][BN]
    ab_lds_bytes = (bm * (bk // 4 + 1) * 8) + (bk * bn * 2)
    epi_lds_bytes = wm * 16 * bn * 2
    lds_bytes = max(ab_lds_bytes, epi_lds_bytes)
    if lds_bytes > 65536:
        raise ValueError(f"{label} LDS={lds_bytes} B exceeds 64 KiB/block")
    if panel < 0 or panel > 32:
        raise ValueError(f"{label} panel_size={panel} must be in [0, 32]")
    return {
        "tile_m": bm,
        "tile_n": bn,
        "tile_k": bk,
        "warps_m": wm,
        "warps_n": wn,
        "threads": threads,
        "panel_size": panel,
        "reg_prefetch": prefetch,
        "lds_bytes": lds_bytes,
    }


def generate_hip_mmac_source(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    small_cfg: Mapping[str, Any] | None = None,
    wide_cfg: Mapping[str, Any] | None = None,
    cu_threshold_blocks_128: int = 80,
) -> str:
    """Generate native HIP C++ FP16->FP32->FP16 gfx936 v_mmac GEMM kernel.

    Key hardware optimizations directly resolving ISA-identified bottlenecks:
    1. Zero-conflict `half4_t A_lds[BM][BK/4 + 1]` (`gcd(BK/4+1, 16) == 1`):
       eliminates 2-way A_lds read bank conflict (+10% measured on BW1000 HCU4).
    2. XOR-swizzled `half4_t B_lds[BK/4][BN]` (`b_swizzle(c) = c ^ ((c>>4)&3)`):
       100% 64-bit `ds_read_b64` with 0.0% read AND 0.0% write LDS bank conflict.
    3. Union-staged 128-bit `uint4` (`global_store_dwordx4`) vectorized C epilogue:
       eliminates 128/128 scalar 16-bit uncoalesced global stores with zero extra LDS.
    4. Single-buffer LDS + optional register-only prefetch (`REG_PF`, zero LDS doubling)
       so streaming wide shapes (e.g. grid_m==1) hide HBM latency at full CU residency.
    5. Built-in 4-regime dispatch (large-2D / large-1D-wide / mid / small) + tail path.
    """
    small = validate_hip_mmac_cfg(
        small_cfg
        or {"tile_m": 64, "tile_n": 64, "tile_k": 32, "warps_m": 2, "warps_n": 2, "panel_size": 0, "reg_prefetch": False},
        "small_cfg",
    )
    wide = validate_hip_mmac_cfg(
        wide_cfg
        or {"tile_m": 128, "tile_n": 128, "tile_k": 32, "warps_m": 2, "warps_n": 2, "panel_size": 0, "reg_prefetch": True},
        "wide_cfg",
    )
    mid = validate_hip_mmac_cfg(mid_cfg, "mid_cfg")
    large = validate_hip_mmac_cfg(large_cfg, "large_cfg")

    return f'''#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdint>

namespace {{

using half4_t = _Float16 __attribute__((ext_vector_type(4)));
using float4_t = float __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int b_swizzle(int col) {{
    return col ^ ((col >> 4) & 3);
}}

__device__ __forceinline__ void swizzle_cta(
    int& bm, int& bn, int grid_m, int grid_n, int panel_size
) {{
    if (panel_size <= 1 || grid_m <= 1) {{
        bn = static_cast<int>(blockIdx.x);
        bm = static_cast<int>(blockIdx.y);
        return;
    }}
    const int linear = static_cast<int>(blockIdx.y) * grid_n + static_cast<int>(blockIdx.x);
    const int panel_blocks = panel_size * grid_n;
    const int panel_id = linear / panel_blocks;
    const int first_m = panel_id * panel_size;
    const int cur_panel_m = min(grid_m - first_m, panel_size);
    const int in_panel = linear - panel_id * panel_blocks;
    bm = first_m + (in_panel % cur_panel_m);
    bn = in_panel / cur_panel_m;
}}

template <int BM, int BN, int BK, int WM, int WN, int PANEL, bool REG_PF>
__global__ __launch_bounds__(WM * WN * 64)
void hip_mmac_gemm_aligned_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {{
    constexpr int THREADS = WM * WN * 64;
    constexpr int A_STRIDE_H4 = BK / 4 + 1;
    constexpr int RM = BM / (WM * 16);
    constexpr int RN = BN / (WN * 16);
    constexpr int K_STEPS = BK / 16;

    constexpr int A_VEC_TOTAL = (BM * BK) / 8;
    constexpr int B_TILE_TOTAL = (BK / 4) * (BN / 4);
    constexpr int A_LOADS = (A_VEC_TOTAL + THREADS - 1) / THREADS;
    constexpr int B_LOADS = (B_TILE_TOTAL + THREADS - 1) / THREADS;

    union SharedStorage {{
        struct {{
            __align__(16) half4_t A_lds[BM][A_STRIDE_H4];
            __align__(16) half4_t B_lds[BK / 4][BN];
        }} ab;
        __align__(16) _Float16 C_epi[WM * 16][BN];
    }};
    __shared__ SharedStorage smem;

    const int grid_m = M / BM;
    const int grid_n = N / BN;
    int bm, bn;
    swizzle_cta(bm, bn, grid_m, grid_n, PANEL);

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;

    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i) {{
        #pragma unroll
        for (int j = 0; j < RN; ++j) {{
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};
        }}
    }}

    const int num_k = K / BK;
    if constexpr (REG_PF) {{
        // Single-buffer LDS + register-only prefetch (zero LDS doubling!)
        #pragma unroll
        for (int s = 0; s < A_LOADS; ++s) {{
            const int vidx = tid + s * THREADS;
            if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {{
                const int r = (vidx * 8) / BK;
                const int c = (vidx * 8) % BK;
                const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + c);
                const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
                smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];
                smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];
            }}
        }}
        #pragma unroll
        for (int s = 0; s < B_LOADS; ++s) {{
            const int tidx = tid + s * THREADS;
            if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {{
                const int k4 = tidx / (BN / 4);
                const int col0 = (tidx % (BN / 4)) * 4;
                const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 0) * N + (n_base + col0));
                const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 1) * N + (n_base + col0));
                const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 2) * N + (n_base + col0));
                const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k4 * 4 + 3) * N + (n_base + col0));
                smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {{r0[0], r1[0], r2[0], r3[0]}};
                smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {{r0[1], r1[1], r2[1], r3[1]}};
                smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {{r0[2], r1[2], r2[2], r3[2]}};
                smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {{r0[3], r1[3], r2[3], r3[3]}};
            }}
        }}
        __syncthreads();

        for (int bk = 0; bk < num_k; ++bk) {{
            const int k_next = (bk + 1) * BK;
            uint4 a_pf[A_LOADS];
            half4_t b_pf0[B_LOADS], b_pf1[B_LOADS], b_pf2[B_LOADS], b_pf3[B_LOADS];
            if (bk + 1 < num_k) {{
                #pragma unroll
                for (int s = 0; s < A_LOADS; ++s) {{
                    const int vidx = tid + s * THREADS;
                    if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {{
                        const int r = (vidx * 8) / BK;
                        const int c = (vidx * 8) % BK;
                        a_pf[s] = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_next + c));
                    }}
                }}
                #pragma unroll
                for (int s = 0; s < B_LOADS; ++s) {{
                    const int tidx = tid + s * THREADS;
                    if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {{
                        const int k4 = tidx / (BN / 4);
                        const int col0 = (tidx % (BN / 4)) * 4;
                        b_pf0[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 0) * N + (n_base + col0));
                        b_pf1[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 1) * N + (n_base + col0));
                        b_pf2[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 2) * N + (n_base + col0));
                        b_pf3[s] = *reinterpret_cast<const half4_t*>(B + (k_next + k4 * 4 + 3) * N + (n_base + col0));
                    }}
                }}
            }}

            #pragma unroll
            for (int ki = 0; ki < K_STEPS; ++ki) {{
                const int k4_lds = ki * 4 + lane_g;
                half4_t a_frag[RM];
                half4_t b_frag[RN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) {{
                    a_frag[i] = smem.ab.A_lds[wm_base + i * 16][k4_lds];
                }}
                #pragma unroll
                for (int j = 0; j < RN; ++j) {{
                    b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];
                }}
                #pragma unroll
                for (int i = 0; i < RM; ++i) {{
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) {{
                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
                    }}
                }}
            }}

            if (bk + 1 < num_k) {{
                __syncthreads();
                #pragma unroll
                for (int s = 0; s < A_LOADS; ++s) {{
                    const int vidx = tid + s * THREADS;
                    if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {{
                        const int r = (vidx * 8) / BK;
                        const int c = (vidx * 8) % BK;
                        const half4_t* hv = reinterpret_cast<const half4_t*>(&a_pf[s]);
                        smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];
                        smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];
                    }}
                }}
                #pragma unroll
                for (int s = 0; s < B_LOADS; ++s) {{
                    const int tidx = tid + s * THREADS;
                    if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {{
                        const int k4 = tidx / (BN / 4);
                        const int col0 = (tidx % (BN / 4)) * 4;
                        smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {{b_pf0[s][0], b_pf1[s][0], b_pf2[s][0], b_pf3[s][0]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {{b_pf0[s][1], b_pf1[s][1], b_pf2[s][1], b_pf3[s][1]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {{b_pf0[s][2], b_pf1[s][2], b_pf2[s][2], b_pf3[s][2]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {{b_pf0[s][3], b_pf1[s][3], b_pf2[s][3], b_pf3[s][3]}};
                    }}
                }}
                __syncthreads();
            }}
        }}
    }} else {{
        for (int bk = 0; bk < num_k; ++bk) {{
            const int k_off = bk * BK;
            #pragma unroll
            for (int s = 0; s < A_LOADS; ++s) {{
                const int vidx = tid + s * THREADS;
                if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {{
                    const int r = (vidx * 8) / BK;
                    const int c = (vidx * 8) % BK;
                    const uint4 v = *reinterpret_cast<const uint4*>(A + (m_base + r) * K + (k_off + c));
                    const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
                    smem.ab.A_lds[r][(c >> 2) + 0] = hv[0];
                    smem.ab.A_lds[r][(c >> 2) + 1] = hv[1];
                }}
            }}
            #pragma unroll
            for (int s = 0; s < B_LOADS; ++s) {{
                const int tidx = tid + s * THREADS;
                if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {{
                    const int k4 = tidx / (BN / 4);
                    const int col0 = (tidx % (BN / 4)) * 4;
                    const half4_t r0 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 0) * N + (n_base + col0));
                    const half4_t r1 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 1) * N + (n_base + col0));
                    const half4_t r2 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 2) * N + (n_base + col0));
                    const half4_t r3 = *reinterpret_cast<const half4_t*>(B + (k_off + k4 * 4 + 3) * N + (n_base + col0));
                    smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {{r0[0], r1[0], r2[0], r3[0]}};
                    smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {{r0[1], r1[1], r2[1], r3[1]}};
                    smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {{r0[2], r1[2], r2[2], r3[2]}};
                    smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {{r0[3], r1[3], r2[3], r3[3]}};
                }}
            }}
            __syncthreads();

            #pragma unroll
            for (int ki = 0; ki < K_STEPS; ++ki) {{
                const int k4_lds = ki * 4 + lane_g;
                half4_t a_frag[RM];
                half4_t b_frag[RN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) {{
                    a_frag[i] = smem.ab.A_lds[wm_base + i * 16][k4_lds];
                }}
                #pragma unroll
                for (int j = 0; j < RN; ++j) {{
                    b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];
                }}
                #pragma unroll
                for (int i = 0; i < RM; ++i) {{
                    #pragma unroll
                    for (int j = 0; j < RN; ++j) {{
                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
                    }}
                }}
            }}
            __syncthreads();
        }}
    }}

    // Union-staged 128-bit coalesced uint4 C epilogue (zero extra LDS)
    constexpr int C_EPI_VECS = (WM * 16 * BN) / 8;
    const int sm_r = warp_m * 16 + lane_r;
    #pragma unroll
    for (int i = 0; i < RM; ++i) {{
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < RN; ++j) {{
            const int sm_c = (warp_n * RN + j) * 16 + lane_g;
            smem.C_epi[sm_r][sm_c + 0] = static_cast<_Float16>(acc[i][j][0]);
            smem.C_epi[sm_r][sm_c + 4] = static_cast<_Float16>(acc[i][j][1]);
            smem.C_epi[sm_r][sm_c + 8] = static_cast<_Float16>(acc[i][j][2]);
            smem.C_epi[sm_r][sm_c + 12] = static_cast<_Float16>(acc[i][j][3]);
        }}
        __syncthreads();
        #pragma unroll
        for (int idx = tid; idx < C_EPI_VECS; idx += THREADS) {{
            const int r_loc = (idx * 8) / BN;
            const int c_loc = (idx * 8) % BN;
            const int wm_idx = r_loc >> 4;
            const int r_in_w = r_loc & 15;
            const int gm = m_base + (wm_idx * RM + i) * 16 + r_in_w;
            *reinterpret_cast<uint4*>(C + gm * N + (n_base + c_loc)) =
                *reinterpret_cast<const uint4*>(&smem.C_epi[r_loc][c_loc]);
        }}
    }}
}}

template <int BM, int BN, int BK, int WM, int WN>
__global__ __launch_bounds__(WM * WN * 64)
void hip_mmac_gemm_tail_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {{
    constexpr int THREADS = WM * WN * 64;
    constexpr int PAD_A = 8;
    constexpr int STRIDE_A = BK + PAD_A;
    constexpr int RM = BM / (WM * 16);
    constexpr int RN = BN / (WN * 16);
    constexpr int K_STEPS = BK / 16;
    constexpr int B_TILE_TOTAL = (BK / 4) * (BN / 4);
    constexpr int B_LOADS = (B_TILE_TOTAL + THREADS - 1) / THREADS;

    union TailShared {{
        struct {{
            __align__(16) _Float16 A_lds[BM][STRIDE_A];
            __align__(16) half4_t B_lds[BK / 4][BN];
        }} ab;
        __align__(16) _Float16 C_epi[WM * 16][BN];
    }};
    __shared__ TailShared smem;

    const int bn = static_cast<int>(blockIdx.x);
    const int bm = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;
    const bool full_mn = (m_base + BM <= M) && (n_base + BN <= N);
    const bool b_vec4_ok = full_mn && ((N & 3) == 0);
    const _Float16* __restrict__ A_f16 = reinterpret_cast<const _Float16*>(A);
    const _Float16* __restrict__ B_f16 = reinterpret_cast<const _Float16*>(B);

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const int num_k = (K + BK - 1) / BK;
    for (int bk = 0; bk < num_k; ++bk) {{
        const int k_off = bk * BK;
        const bool full_k = (k_off + BK <= K);

        if (full_mn && full_k) {{
            #pragma unroll
            for (int idx = tid; idx < BM * BK; idx += THREADS) {{
                const int r = idx / BK;
                const int c = idx % BK;
                smem.ab.A_lds[r][c] = A_f16[(m_base + r) * K + (k_off + c)];
            }}
            if (b_vec4_ok) {{
                #pragma unroll
                for (int s = 0; s < B_LOADS; ++s) {{
                    const int tidx = tid + s * THREADS;
                    if (tidx < B_TILE_TOTAL) {{
                        const int k4 = tidx / (BN / 4);
                        const int col0 = (tidx % (BN / 4)) * 4;
                        const half4_t r0 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 0) * N + (n_base + col0));
                        const half4_t r1 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 1) * N + (n_base + col0));
                        const half4_t r2 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 2) * N + (n_base + col0));
                        const half4_t r3 = *reinterpret_cast<const half4_t*>(B_f16 + (k_off + k4 * 4 + 3) * N + (n_base + col0));
                        smem.ab.B_lds[k4][b_swizzle(col0 + 0)] = {{r0[0], r1[0], r2[0], r3[0]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 1)] = {{r0[1], r1[1], r2[1], r3[1]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 2)] = {{r0[2], r1[2], r2[2], r3[2]}};
                        smem.ab.B_lds[k4][b_swizzle(col0 + 3)] = {{r0[3], r1[3], r2[3], r3[3]}};
                    }}
                }}
            }} else {{
                for (int idx = tid; idx < (BK / 4) * BN; idx += THREADS) {{
                    const int k4 = idx / BN;
                    const int c = idx % BN;
                    const int gn = n_base + c;
                    smem.ab.B_lds[k4][b_swizzle(c)] = {{
                        B_f16[(k_off + k4 * 4 + 0) * N + gn],
                        B_f16[(k_off + k4 * 4 + 1) * N + gn],
                        B_f16[(k_off + k4 * 4 + 2) * N + gn],
                        B_f16[(k_off + k4 * 4 + 3) * N + gn],
                    }};
                }}
            }}
        }} else {{
            for (int idx = tid; idx < BM * BK; idx += THREADS) {{
                const int r = idx / BK;
                const int c = idx % BK;
                const int gm = m_base + r;
                const int gk = k_off + c;
                smem.ab.A_lds[r][c] = (gm < M && gk < K) ? A_f16[gm * K + gk] : static_cast<_Float16>(0.0f);
            }}
            for (int idx = tid; idx < (BK / 4) * BN; idx += THREADS) {{
                const int k4 = idx / BN;
                const int c = idx % BN;
                const int gn = n_base + c;
                const int k0 = k_off + k4 * 4;
                smem.ab.B_lds[k4][b_swizzle(c)] = {{
                    (k0 + 0 < K && gn < N) ? B_f16[(k0 + 0) * N + gn] : static_cast<_Float16>(0.0f),
                    (k0 + 1 < K && gn < N) ? B_f16[(k0 + 1) * N + gn] : static_cast<_Float16>(0.0f),
                    (k0 + 2 < K && gn < N) ? B_f16[(k0 + 2) * N + gn] : static_cast<_Float16>(0.0f),
                    (k0 + 3 < K && gn < N) ? B_f16[(k0 + 3) * N + gn] : static_cast<_Float16>(0.0f),
                }};
            }}
        }}
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < K_STEPS; ++ki) {{
            const int k_lds = ki * 16 + lane_g * 4;
            const int k4_lds = ki * 4 + lane_g;
            half4_t a_frag[RM];
            half4_t b_frag[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_frag[i] = *reinterpret_cast<const half4_t*>(&smem.ab.A_lds[wm_base + i * 16][k_lds]);
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_frag[j] = smem.ab.B_lds[k4_lds][b_swizzle(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_frag[i], b_frag[j], acc[i][j]);
        }}
        __syncthreads();
    }}

    if (full_mn && ((N & 7) == 0)) {{
        constexpr int C_EPI_VECS = (WM * 16 * BN) / 8;
        const int sm_r = warp_m * 16 + lane_r;
        #pragma unroll
        for (int i = 0; i < RM; ++i) {{
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < RN; ++j) {{
                const int sm_c = (warp_n * RN + j) * 16 + lane_g;
                smem.C_epi[sm_r][sm_c + 0] = static_cast<_Float16>(acc[i][j][0]);
                smem.C_epi[sm_r][sm_c + 4] = static_cast<_Float16>(acc[i][j][1]);
                smem.C_epi[sm_r][sm_c + 8] = static_cast<_Float16>(acc[i][j][2]);
                smem.C_epi[sm_r][sm_c + 12] = static_cast<_Float16>(acc[i][j][3]);
            }}
            __syncthreads();
            #pragma unroll
            for (int idx = tid; idx < C_EPI_VECS; idx += THREADS) {{
                const int r_loc = (idx * 8) / BN;
                const int c_loc = (idx * 8) % BN;
                const int wm_idx = r_loc >> 4;
                const int r_in_w = r_loc & 15;
                const int gm = m_base + (wm_idx * RM + i) * 16 + r_in_w;
                *reinterpret_cast<uint4*>(C + gm * N + (n_base + c_loc)) =
                    *reinterpret_cast<const uint4*>(&smem.C_epi[r_loc][c_loc]);
            }}
        }}
    }} else {{
        #pragma unroll
        for (int i = 0; i < RM; ++i) {{
            const int gm = m_base + (warp_m * RM + i) * 16 + lane_r;
            if (gm < M) {{
                #pragma unroll
                for (int j = 0; j < RN; ++j) {{
                    const int gn_base = n_base + (warp_n * RN + j) * 16 + lane_g;
                    if (gn_base + 0 < N) C[gm * N + gn_base + 0] = __float2half(acc[i][j][0]);
                    if (gn_base + 4 < N) C[gm * N + gn_base + 4] = __float2half(acc[i][j][1]);
                    if (gn_base + 8 < N) C[gm * N + gn_base + 8] = __float2half(acc[i][j][2]);
                    if (gn_base + 12 < N) C[gm * N + gn_base + 12] = __float2half(acc[i][j][3]);
                }}
            }}
        }}
    }}
}}

template <int BM, int BN, int BK, int WM, int WN, int PANEL, bool PREFETCH>
inline void launch_mmac(const __half* A, const __half* B, __half* C, int M, int K, int N, hipStream_t stream) {{
    dim3 block(static_cast<unsigned int>(WM * WN * 64));
    if ((M % BM == 0) && (N % BN == 0) && (K % BK == 0)) {{
        dim3 grid(static_cast<unsigned int>(N / BN), static_cast<unsigned int>(M / BM));
        hipLaunchKernelGGL(
            (hip_mmac_gemm_aligned_kernel<BM, BN, BK, WM, WN, PANEL, PREFETCH>),
            grid, block, 0, stream, A, B, C, M, K, N
        );
    }} else {{
        dim3 grid(static_cast<unsigned int>((N + BN - 1) / BN), static_cast<unsigned int>((M + BM - 1) / BM));
        hipLaunchKernelGGL(
            (hip_mmac_gemm_tail_kernel<BM, BN, BK, WM, WN>),
            grid, block, 0, stream, A, B, C, M, K, N
        );
    }}
}}

}}  // namespace

void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C) {{
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA/HCU tensors required");
    TORCH_CHECK(A.scalar_type() == torch::kFloat16 && B.scalar_type() == torch::kFloat16 && C.scalar_type() == torch::kFloat16, "FP16 required");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(), "Contiguous tensors required");
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    const __half* a_ptr = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const __half* b_ptr = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());
    __half* c_ptr = reinterpret_cast<__half*>(C.data_ptr<at::Half>());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    const int blocks_128 = ((M + 127) / 128) * ((N + 127) / 128);
    const int grid_m_large = M / {large["tile_m"]};
    const int grid_n_large = N / {large["tile_n"]};
    const int blocks_mid = ((M + {mid["tile_m"]} - 1) / {mid["tile_m"]}) * ((N + {mid["tile_n"]} - 1) / {mid["tile_n"]});
    if (grid_m_large >= 2 && grid_n_large >= 2 && grid_m_large * grid_n_large >= {int(cu_threshold_blocks_128)}) {{
        launch_mmac<{large["tile_m"]}, {large["tile_n"]}, {large["tile_k"]}, {large["warps_m"]}, {large["warps_n"]}, {large["panel_size"]}, {str(large["reg_prefetch"]).lower()}>(a_ptr, b_ptr, c_ptr, M, K, N, stream);
    }} else if (blocks_128 >= {int(cu_threshold_blocks_128)} && M == {wide["tile_m"]} && N >= {wide["tile_n"]}) {{
        launch_mmac<{wide["tile_m"]}, {wide["tile_n"]}, {wide["tile_k"]}, {wide["warps_m"]}, {wide["warps_n"]}, {wide["panel_size"]}, {str(wide["reg_prefetch"]).lower()}>(a_ptr, b_ptr, c_ptr, M, K, N, stream);
    }} else if (M < {mid["tile_m"]} || N < {mid["tile_n"]} || blocks_mid < ({int(cu_threshold_blocks_128)} / 4)) {{
        launch_mmac<{small["tile_m"]}, {small["tile_n"]}, {small["tile_k"]}, {small["warps_m"]}, {small["warps_n"]}, {small["panel_size"]}, {str(small["reg_prefetch"]).lower()}>(a_ptr, b_ptr, c_ptr, M, K, N, stream);
    }} else {{
        launch_mmac<{mid["tile_m"]}, {mid["tile_n"]}, {mid["tile_k"]}, {mid["warps_m"]}, {mid["warps_n"]}, {mid["panel_size"]}, {str(mid["reg_prefetch"]).lower()}>(a_ptr, b_ptr, c_ptr, M, K, N, stream);
    }}
}}
'''


def build_hip_mmac_module(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    small_cfg: Mapping[str, Any] | None = None,
    wide_cfg: Mapping[str, Any] | None = None,
    cu_threshold_blocks_128: int = 80,
    build_dir: str | Path | None = None,
):
    """Compile and load a zero-wrapper native HIP MMAC PyTorch extension."""
    from torch.utils.cpp_extension import load_inline

    arch = _detect_hcu_arch()
    cuda_src = generate_hip_mmac_source(
        mid_cfg=mid_cfg,
        large_cfg=large_cfg,
        small_cfg=small_cfg,
        wide_cfg=wide_cfg,
        cu_threshold_blocks_128=cu_threshold_blocks_128,
    )
    h = hashlib.sha256(f"{arch}:{cuda_src}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_fp16_{h}"
    if build_dir is not None:
        bdir = Path(build_dir) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    else:
        bdir_str = None

    cpp_decl = "void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);"
    extra_inc = [
        str(p)
        for p in (Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"), Path(__file__).resolve().parent)
        if p.is_dir()
    ]
    mod = load_inline(
        name=ext_name,
        cpp_sources=cpp_decl,
        cuda_sources=cuda_src,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        extra_include_paths=extra_inc,
        build_directory=bdir_str,
        verbose=False,
    )
    return mod.hip_mmac_gemm_fp16, cuda_src


def compose_hip_mmac_module_source(
    *,
    mid_cfg: Mapping[str, Any],
    large_cfg: Mapping[str, Any],
    small_cfg: Mapping[str, Any] | None = None,
    wide_cfg: Mapping[str, Any] | None = None,
    cu_threshold_blocks_128: int = 80,
) -> str:
    """Emit a standalone zero-wrapper candidate.py module backed by native HIP MMAC C++."""
    hip_src = generate_hip_mmac_source(
        mid_cfg=mid_cfg,
        large_cfg=large_cfg,
        small_cfg=small_cfg,
        wide_cfg=wide_cfg,
        cu_threshold_blocks_128=cu_threshold_blocks_128,
    )
    return f'''"""Auto-composed zero-wrapper HIP-Direct FP16->FP32->FP16 MMAC kernel (BW1000 gfx936).

Uses XOR-swizzled half4_t B_lds (100% ds_read_b64, 0% bank conflict) and union-staged
128-bit uint4 coalesced C epilogue (100% global_store_dwordx4) with pure C++ dispatch.
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

HIP_SOURCE = {hip_src!r}

_COMPILED_CACHE = {{}}


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    if arch in _COMPILED_CACHE:
        return _COMPILED_CACHE[arch]
    h = hashlib.sha256(f"{{arch}}:{{HIP_SOURCE}}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_fp16_{{h}}"
    cache_root = os.environ.get("HLK_HIP_CACHE_DIR")
    bdir_str = None
    if cache_root:
        bdir = Path(cache_root) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    extra_inc = [
        str(p)
        for p in (Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"),)
        if p.is_dir()
    ]
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=HIP_SOURCE,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={{arch}}"],
        extra_include_paths=extra_inc,
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_mmac_gemm_fp16
    _COMPILED_CACHE[arch] = fn
    return fn
'''


def generate_hip_mmac_h2_source() -> str:
    """Generate unified H2 pure-HIP FP16->FP32->FP16 gfx936 MMAC backend.

    Combines all Stage 1 + Stage 2 BW1000-verified winners with 0 B scratch spill
    and 0.00% LDS bank conflict across all 10 layered shapes + arbitrary tails:
    1. Large 2D/tall/wide (blocks_128 >= 128): 128x128x32 (256T, 128 VGPR, 2 blk/CU,
       split-role 128-bit uint4 A+B loader, 0.00% BC swizzle, single-buf REG_PF,
       3-shuffle warp_shuffle_epilogue).
    2. Medium high-concurrency (blocks_64 >= 128, K % 64 == 0): 64x64x64 (256T,
       64 VGPR, 4 blk/CU, 0.00% BC swizzle, warp_shuffle_epilogue).
    3. Underfilled wide large-K (128x128 blocks < 64, K >= 1024): 2-Kernel Split-K
       128x128x32 + static cached FP32 workspace + vectorized float4->half4 reduce.
    4. Small / narrow / K%16==0 odd-K (e.g. 256^3, 64x1024x512, 512x1040x512):
       2-Kernel Split-K 32x64x32 with zero-branch single BK=16 peel step.
    5. Arbitrary non-16-divisible fallback: bounds-guarded 64x64x32 tail kernel.
    """
    primitives_text = (Path(__file__).resolve().parent / "hip_primitives.cuh").read_text(encoding="utf-8")
    # Inline primitives (strip #pragma once & duplicate includes) so generated source is 100% standalone
    prim_body = "\n".join(
        ln for ln in primitives_text.splitlines()
        if not ln.strip().startswith("#pragma once")
    )
    return f'''{prim_body}
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {{

using namespace hlk_gfx936;

// =========================================================================
// Kernel 1 (L1/L2/L3/L4): 128x128x32 (256T, VGPR=128, 0 B spill, 2 blk/CU, 0.00% BC)
// =========================================================================
template <int PANEL>
__global__ __launch_bounds__(256)
void hip_mmac_h2_128x128x32_regpf_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {{
    constexpr int BM = 128, BN = 128, BK = 32, WM = 2, WN = 2, RM = 4, RN = 4;
    __shared__ __align__(16) half4_t A_lds[BM / 2][16];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    int bm, bn;
    swizzle_cta(bm, bn, M / BM, N / BN, PANEL);

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const bool is_a = (tid < 128);
    const int lid = tid & 127;
    const int a_r0 = lid >> 2;
    const int a_c0 = (lid & 3) << 3;
    const int b_k4 = lid >> 4;
    const int b_col0 = (lid & 15) << 3;

    const __half* a_ptr = A + static_cast<int64_t>(m_base + a_r0) * K + a_c0;
    const __half* b_ptr = B + static_cast<int64_t>(b_k4 * 4) * N + (n_base + b_col0);
    const int64_t a_row_step = static_cast<int64_t>(32) * K;
    const int64_t b_k_step = static_cast<int64_t>(BK) * N;

    auto issue_pf = [&](const __half* ap, const __half* bp, uint4 pf[4]) {{
        if (is_a) {{
            pf[0] = *reinterpret_cast<const uint4*>(ap);
            pf[1] = *reinterpret_cast<const uint4*>(ap + a_row_step);
            pf[2] = *reinterpret_cast<const uint4*>(ap + 2 * a_row_step);
            pf[3] = *reinterpret_cast<const uint4*>(ap + 3 * a_row_step);
        }} else {{
            pf[0] = *reinterpret_cast<const uint4*>(bp);
            pf[1] = *reinterpret_cast<const uint4*>(bp + N);
            pf[2] = *reinterpret_cast<const uint4*>(bp + 2 * N);
            pf[3] = *reinterpret_cast<const uint4*>(bp + 3 * N);
        }}
    }};

    auto commit_pf = [&](const uint4 pf[4]) {{
        if (is_a) {{
            const int k4 = a_c0 >> 2;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {{
                const int r = a_r0 + s * 32;
                const half4_t* hv = reinterpret_cast<const half4_t*>(&pf[s]);
                A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 0)] = hv[0];
                A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 1)] = hv[1];
            }}
        }} else {{
            const _Float16* p0 = reinterpret_cast<const _Float16*>(&pf[0]);
            const _Float16* p1 = reinterpret_cast<const _Float16*>(&pf[1]);
            const _Float16* p2 = reinterpret_cast<const _Float16*>(&pf[2]);
            const _Float16* p3 = reinterpret_cast<const _Float16*>(&pf[3]);
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                B_lds[b_k4][b_swizzle_0bc(b_col0 + e)] = {{p0[e], p1[e], p2[e], p3[e]}};
        }}
    }};

    const int num_k = K / BK;
    uint4 pf[4];
    issue_pf(a_ptr, b_ptr, pf);
    commit_pf(pf);
    __syncthreads();
    a_ptr += BK;
    b_ptr += b_k_step;

    for (int bk = 0; bk < num_k; ++bk) {{
        if (bk + 1 < num_k) {{
            issue_pf(a_ptr, b_ptr, pf);
            a_ptr += BK;
            b_ptr += b_k_step;
        }}
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {{
            const int k4 = ki * 4 + lane_g;
            half4_t b_frag[RN];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_frag[j] = B_lds[k4][b_swizzle_0bc(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {{
                const int r = wm_base + i * 16;
                const half4_t af = A_lds[r >> 1][a_phys_bk32_0bc(r, k4)];
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(af, b_frag[j], acc[i][j]);
            }}
        }}
        if (bk + 1 < num_k) {{
            __syncthreads();
            commit_pf(pf);
            __syncthreads();
        }}
    }}
    warp_shuffle_store_c_fp16<RM, RN>(acc, C, M, N, m_base, n_base, warp_m, warp_n, lane_r, lane_g);
}}

// =========================================================================
// Kernel 2 (M1/M3): 64x64x64 (256T, VGPR=64, 0 B spill, 4 blk/CU, 0.00% BC)
// =========================================================================
template <int PANEL>
__global__ __launch_bounds__(256)
void hip_mmac_h2_64x64x64_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {{
    constexpr int BM = 64, BN = 64, BK = 64, WM = 2, WN = 2, RM = 2, RN = 2;
    __shared__ __align__(16) half4_t A_lds[BM][16];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    int bm, bn;
    swizzle_cta(bm, bn, M / BM, N / BN, PANEL);

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const bool is_a = (tid < 128);
    const int lid = tid & 127;
    const int a_r0 = lid >> 3;
    const int a_c0 = (lid & 7) << 3;
    const int a_k4 = a_c0 >> 2;
    const int b_k4 = lid >> 3;
    const int b_col0 = (lid & 7) << 3;

    const __half* a_ptr = A + static_cast<int64_t>(m_base + a_r0) * K + a_c0;
    const __half* b_ptr = B + static_cast<int64_t>(b_k4 * 4) * N + (n_base + b_col0);
    const int64_t a_row_step = static_cast<int64_t>(16) * K;
    const int64_t b_k_step = static_cast<int64_t>(BK) * N;

    const int num_k = K / BK;
    for (int bk = 0; bk < num_k; ++bk) {{
        if (is_a) {{
            #pragma unroll
            for (int s = 0; s < 4; ++s) {{
                const uint4 u = *reinterpret_cast<const uint4*>(a_ptr + s * a_row_step);
                const half4_t* h = reinterpret_cast<const half4_t*>(&u);
                const int r = a_r0 + s * 16;
                A_lds[r][a_phys_bk64_0bc(r, a_k4 + 0)] = h[0];
                A_lds[r][a_phys_bk64_0bc(r, a_k4 + 1)] = h[1];
            }}
            a_ptr += BK;
        }} else {{
            const uint4 u0 = *reinterpret_cast<const uint4*>(b_ptr);
            const uint4 u1 = *reinterpret_cast<const uint4*>(b_ptr + N);
            const uint4 u2 = *reinterpret_cast<const uint4*>(b_ptr + 2 * N);
            const uint4 u3 = *reinterpret_cast<const uint4*>(b_ptr + 3 * N);
            b_ptr += b_k_step;
            const _Float16* p0 = reinterpret_cast<const _Float16*>(&u0);
            const _Float16* p1 = reinterpret_cast<const _Float16*>(&u1);
            const _Float16* p2 = reinterpret_cast<const _Float16*>(&u2);
            const _Float16* p3 = reinterpret_cast<const _Float16*>(&u3);
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                B_lds[b_k4][b_swizzle_0bc(b_col0 + e)] = {{p0[e], p1[e], p2[e], p3[e]}};
        }}
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {{
            const int k4 = ki * 4 + lane_g;
            half4_t a_f[RM], b_f[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_f[i] = A_lds[wm_base + i * 16][a_phys_bk64_0bc(wm_base + i * 16, k4)];
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_f[j] = B_lds[k4][b_swizzle_0bc(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_f[i], b_f[j], acc[i][j]);
        }}
        __syncthreads();
    }}
    warp_shuffle_store_c_fp16<RM, RN>(acc, C, M, N, m_base, n_base, warp_m, warp_n, lane_r, lane_g);
}}

// =========================================================================
// Kernel 3 (S1/S2/M2/M4): Unified 2-Kernel Split-K + Zero-Branch BK=16 Tail
// =========================================================================
template <int BM, int BN, int WM, int WN>
__global__ __launch_bounds__(WM * WN * 64)
void hip_mmac_h2_splitk_stage1_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    float* __restrict__ W,
    int M, int K, int N,
    int split_k
) {{
    constexpr int BK = 32;
    constexpr int THREADS = WM * WN * 64;
    constexpr int RM = BM / (WM * 16);
    constexpr int RN = BN / (WN * 16);
    constexpr int A_VEC_TOTAL = (BM * BK) / 8;
    constexpr int B_TILE_TOTAL = (BK / 4) * (BN / 4);
    constexpr int A_LOADS = (A_VEC_TOTAL + THREADS - 1) / THREADS;
    constexpr int B_LOADS = (B_TILE_TOTAL + THREADS - 1) / THREADS;

    __shared__ __align__(16) half4_t A_lds[BM / 2][16];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    const int bn = blockIdx.x;
    const int bm = blockIdx.y;
    const int sk = blockIdx.z;

    const int total_k16 = K / 16;
    const int k16_per = (total_k16 + split_k - 1) / split_k;
    const int k16_aligned = (k16_per >= 2) ? ((k16_per + 1) & ~1) : k16_per;
    const int k16_start = sk * k16_aligned;
    const int k16_end = min(total_k16, k16_start + k16_aligned);

    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid / WN;
    const int warp_n = wid % WN;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    if (k16_start < k16_end) {{
        const int k_start = k16_start * 16;
        const int k_len = (k16_end - k16_start) * 16;
        const int num_k32 = k_len / 32;
        const bool has_k16_tail = ((k_len & 31) == 16);

        for (int bk = 0; bk < num_k32; ++bk) {{
            const int k_off = k_start + bk * 32;
            #pragma unroll
            for (int s = 0; s < A_LOADS; ++s) {{
                const int vidx = tid + s * THREADS;
                if (A_VEC_TOTAL % THREADS == 0 || vidx < A_VEC_TOTAL) {{
                    const int r = vidx >> 2;
                    const int c = (vidx & 3) << 3;
                    const uint4 v = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m_base + r) * K + (k_off + c));
                    const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
                    const int k4 = c >> 2;
                    A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 0)] = hv[0];
                    A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 1)] = hv[1];
                }}
            }}
            #pragma unroll
            for (int s = 0; s < B_LOADS; ++s) {{
                const int tidx = tid + s * THREADS;
                if (B_TILE_TOTAL % THREADS == 0 || tidx < B_TILE_TOTAL) {{
                    const int k4 = tidx / (BN / 4);
                    const int col0 = (tidx % (BN / 4)) * 4;
                    const half4_t r0 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 0) * N + (n_base + col0));
                    const half4_t r1 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 1) * N + (n_base + col0));
                    const half4_t r2 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 2) * N + (n_base + col0));
                    const half4_t r3 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 3) * N + (n_base + col0));
                    B_lds[k4][b_swizzle_0bc(col0 + 0)] = {{r0[0], r1[0], r2[0], r3[0]}};
                    B_lds[k4][b_swizzle_0bc(col0 + 1)] = {{r0[1], r1[1], r2[1], r3[1]}};
                    B_lds[k4][b_swizzle_0bc(col0 + 2)] = {{r0[2], r1[2], r2[2], r3[2]}};
                    B_lds[k4][b_swizzle_0bc(col0 + 3)] = {{r0[3], r1[3], r2[3], r3[3]}};
                }}
            }}
            __syncthreads();
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {{
                const int k4 = ki * 4 + lane_g;
                half4_t a_f[RM], b_f[RN];
                #pragma unroll
                for (int i = 0; i < RM; ++i) {{
                    const int r = wm_base + i * 16;
                    a_f[i] = A_lds[r >> 1][a_phys_bk32_0bc(r, k4)];
                }}
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    b_f[j] = B_lds[k4][b_swizzle_0bc(wn_base + j * 16)];
                #pragma unroll
                for (int i = 0; i < RM; ++i)
                    #pragma unroll
                    for (int j = 0; j < RN; ++j)
                        acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_f[i], b_f[j], acc[i][j]);
            }}
            __syncthreads();
        }}

        if (has_k16_tail) {{
            const int k_off = k_start + num_k32 * 32;
            constexpr int A16_VECS = (BM * 16) / 8;
            constexpr int B16_TILES = 4 * (BN / 4);
            #pragma unroll
            for (int vidx = tid; vidx < A16_VECS; vidx += THREADS) {{
                const int r = vidx >> 1;
                const int c = (vidx & 1) << 3;
                const uint4 v = *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m_base + r) * K + (k_off + c));
                const half4_t* hv = reinterpret_cast<const half4_t*>(&v);
                const int k4 = c >> 2;
                A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 0)] = hv[0];
                A_lds[r >> 1][a_phys_bk32_0bc(r, k4 + 1)] = hv[1];
            }}
            #pragma unroll
            for (int tidx = tid; tidx < B16_TILES; tidx += THREADS) {{
                const int k4 = tidx / (BN / 4);
                const int col0 = (tidx % (BN / 4)) * 4;
                const half4_t r0 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 0) * N + (n_base + col0));
                const half4_t r1 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 1) * N + (n_base + col0));
                const half4_t r2 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 2) * N + (n_base + col0));
                const half4_t r3 = *reinterpret_cast<const half4_t*>(B + static_cast<int64_t>(k_off + k4 * 4 + 3) * N + (n_base + col0));
                B_lds[k4][b_swizzle_0bc(col0 + 0)] = {{r0[0], r1[0], r2[0], r3[0]}};
                B_lds[k4][b_swizzle_0bc(col0 + 1)] = {{r0[1], r1[1], r2[1], r3[1]}};
                B_lds[k4][b_swizzle_0bc(col0 + 2)] = {{r0[2], r1[2], r2[2], r3[2]}};
                B_lds[k4][b_swizzle_0bc(col0 + 3)] = {{r0[3], r1[3], r2[3], r3[3]}};
            }}
            __syncthreads();
            const int k4 = lane_g;
            half4_t a_f[RM], b_f[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) {{
                const int r = wm_base + i * 16;
                a_f[i] = A_lds[r >> 1][a_phys_bk32_0bc(r, k4)];
            }}
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_f[j] = B_lds[k4][b_swizzle_0bc(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_f[i], b_f[j], acc[i][j]);
        }}
    }}

    warp_shuffle_store_w_fp32<RM, RN>(
        acc, W + static_cast<int64_t>(sk) * M * N, M, N, m_base, n_base, warp_m, warp_n, lane_r, lane_g
    );
}}

// =========================================================================
// Kernel 4 (Arbitrary Non-16-Divisible Tail Fallback): Bounds-Guarded 64x64x32
// =========================================================================
__global__ __launch_bounds__(256)
void hip_mmac_h2_generic_tail_kernel(
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    __half* __restrict__ C,
    int M, int K, int N
) {{
    constexpr int BM = 64, BN = 64, BK = 32, WM = 2, WN = 2, RM = 2, RN = 2, THREADS = 256;
    __shared__ __align__(16) _Float16 A_lds[BM][BK + 8];
    __shared__ __align__(16) half4_t B_lds[BK / 4][BN];

    const int bn = blockIdx.x;
    const int bm = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int warp_m = wid >> 1;
    const int warp_n = wid & 1;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int m_base = bm * BM;
    const int n_base = bn * BN;
    const int wm_base = warp_m * RM * 16 + lane_r;
    const int wn_base = warp_n * RN * 16 + lane_r;

    const _Float16* A_f16 = reinterpret_cast<const _Float16*>(A);
    const _Float16* B_f16 = reinterpret_cast<const _Float16*>(B);
    const _Float16 zero_h = static_cast<_Float16>(0.0f);

    float4_t acc[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int j = 0; j < RN; ++j)
            acc[i][j] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const int num_k = (K + BK - 1) / BK;
    for (int bk = 0; bk < num_k; ++bk) {{
        const int k_off = bk * BK;
        for (int idx = tid; idx < BM * BK; idx += THREADS) {{
            const int r = idx / BK;
            const int c = idx % BK;
            const int gm = m_base + r;
            const int gk = k_off + c;
            A_lds[r][c] = (gm < M && gk < K) ? A_f16[static_cast<int64_t>(gm) * K + gk] : zero_h;
        }}
        for (int idx = tid; idx < (BK / 4) * BN; idx += THREADS) {{
            const int k4 = idx / BN;
            const int c = idx % BN;
            const int gn = n_base + c;
            const int gk0 = k_off + k4 * 4;
            B_lds[k4][b_swizzle_0bc(c)] = {{
                (gk0 + 0 < K && gn < N) ? B_f16[static_cast<int64_t>(gk0 + 0) * N + gn] : zero_h,
                (gk0 + 1 < K && gn < N) ? B_f16[static_cast<int64_t>(gk0 + 1) * N + gn] : zero_h,
                (gk0 + 2 < K && gn < N) ? B_f16[static_cast<int64_t>(gk0 + 2) * N + gn] : zero_h,
                (gk0 + 3 < K && gn < N) ? B_f16[static_cast<int64_t>(gk0 + 3) * N + gn] : zero_h
            }};
        }}
        __syncthreads();
        #pragma unroll
        for (int ki = 0; ki < 2; ++ki) {{
            const int k4 = ki * 4 + lane_g;
            half4_t a_f[RM], b_f[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                a_f[i] = *reinterpret_cast<const half4_t*>(&A_lds[wm_base + i * 16][k4 * 4]);
            #pragma unroll
            for (int j = 0; j < RN; ++j)
                b_f[j] = B_lds[k4][b_swizzle_0bc(wn_base + j * 16)];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int j = 0; j < RN; ++j)
                    acc[i][j] = __builtin_amdgcn_mmac_f32_16x16x16f16(a_f[i], b_f[j], acc[i][j]);
        }}
        __syncthreads();
    }}
    warp_shuffle_store_c_fp16<RM, RN>(acc, C, M, N, m_base, n_base, warp_m, warp_n, lane_r, lane_g);
}}

static torch::Tensor g_h2_workspace;

inline float* get_h2_workspace(int64_t elems, const torch::Tensor& ref) {{
    if (!g_h2_workspace.defined() || g_h2_workspace.numel() < elems || g_h2_workspace.device() != ref.device()) {{
        g_h2_workspace = torch::empty({{elems}}, ref.options().dtype(torch::kFloat32));
    }}
    return g_h2_workspace.data_ptr<float>();
}}

inline void launch_splitk_reduce(const float* w, __half* c, int64_t mn4, int split_k, hipStream_t stream) {{
    dim3 rg(static_cast<unsigned int>((mn4 + 255) / 256));
    if (split_k == 2)      hipLaunchKernelGGL((splitk_reduce_vec4_kernel<2>), rg, dim3(256), 0, stream, w, c, mn4);
    else if (split_k == 4) hipLaunchKernelGGL((splitk_reduce_vec4_kernel<4>), rg, dim3(256), 0, stream, w, c, mn4);
    else if (split_k == 8) hipLaunchKernelGGL((splitk_reduce_vec4_kernel<8>), rg, dim3(256), 0, stream, w, c, mn4);
}}

}}  // namespace

void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C) {{
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda(), "CUDA/HCU tensors required");
    TORCH_CHECK(A.scalar_type() == torch::kFloat16 && B.scalar_type() == torch::kFloat16 && C.scalar_type() == torch::kFloat16, "FP16 required");
    TORCH_CHECK(A.is_contiguous() && B.is_contiguous() && C.is_contiguous(), "Contiguous tensors required");
    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));
    const __half* a = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const __half* b = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());
    __half* c = reinterpret_cast<__half*>(C.data_ptr<at::Half>());
    hipStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t mn = static_cast<int64_t>(M) * N;
    const bool align_128_32 = ((M % 128) == 0 && (N % 128) == 0 && (K % 32) == 0);
    const bool align_64_64  = ((M % 64) == 0  && (N % 64) == 0  && (K % 64) == 0);
    const bool align_32x64_16 = ((M % 32) == 0 && (N % 64) == 0 && (K % 16) == 0 && K >= 128);

    const int blocks_128 = align_128_32 ? ((M / 128) * (N / 128)) : 0;
    const int blocks_64  = align_64_64  ? ((M / 64) * (N / 64))   : 0;

    if (align_128_32 && blocks_128 >= 128) {{
        // Large 2D/tall/wide (2048^3, L2_wide, L3_tall, L4_rect): 128x128x32 REG_PF 2 blk/CU, 0.00% BC
        dim3 grid(static_cast<unsigned int>(N / 128), static_cast<unsigned int>(M / 128));
        if ((M / 128) >= 8) {{
            hipLaunchKernelGGL((hip_mmac_h2_128x128x32_regpf_kernel<8>), grid, dim3(256), 0, stream, a, b, c, M, K, N);
        }} else {{
            hipLaunchKernelGGL((hip_mmac_h2_128x128x32_regpf_kernel<0>), grid, dim3(256), 0, stream, a, b, c, M, K, N);
        }}
    }} else if (align_128_32 && blocks_128 >= 16 && blocks_128 < 64 && K >= 1024 && mn <= 1048576) {{
        // Underfilled wide/tall large-K (e.g. M2_wide 128x2048x4096): 2-Kernel Split-K 128x128x32
        const int sk = (blocks_128 <= 32) ? 4 : 2;
        float* w = get_h2_workspace(static_cast<int64_t>(sk) * mn, A);
        dim3 grid(static_cast<unsigned int>(N / 128), static_cast<unsigned int>(M / 128), static_cast<unsigned int>(sk));
        hipLaunchKernelGGL((hip_mmac_h2_splitk_stage1_kernel<128, 128, 2, 2>), grid, dim3(256), 0, stream, a, b, w, M, K, N, sk);
        launch_splitk_reduce(w, c, mn / 4, sk, stream);
    }} else if (align_64_64 && blocks_64 >= 128) {{
        // Medium high-concurrency (M1_sq 1024^3, M3_tall 4096x1024x256): 64x64x64 4 blk/CU
        dim3 grid(static_cast<unsigned int>(N / 64), static_cast<unsigned int>(M / 64));
        hipLaunchKernelGGL((hip_mmac_h2_64x64x64_kernel<8>), grid, dim3(256), 0, stream, a, b, c, M, K, N);
    }} else if (align_32x64_16) {{
        // Small / narrow / K%16==0 odd-K (S1_sq, S2_narrow, M4_oddK): 2-Kernel Split-K 32x64x32 + BK=16 peel
        const int blocks_32x64 = (M / 32) * (N / 64);
        int sk = 2;
        if (blocks_32x64 * 8 <= 160 && K >= 512) sk = 8;
        else if (blocks_32x64 * 4 <= 160 && K >= 256) sk = 4;
        else sk = 2;
        float* w = get_h2_workspace(static_cast<int64_t>(sk) * mn, A);
        dim3 grid(static_cast<unsigned int>(N / 64), static_cast<unsigned int>(M / 32), static_cast<unsigned int>(sk));
        hipLaunchKernelGGL((hip_mmac_h2_splitk_stage1_kernel<32, 64, 1, 2>), grid, dim3(128), 0, stream, a, b, w, M, K, N, sk);
        launch_splitk_reduce(w, c, mn / 4, sk, stream);
    }} else {{
        // General non-16-divisible tail fallback (e.g., K=270, K=530, odd M/N)
        dim3 grid(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((M + 63) / 64));
        hipLaunchKernelGGL(hip_mmac_h2_generic_tail_kernel, grid, dim3(256), 0, stream, a, b, c, M, K, N);
    }}
}}
'''


def build_hip_mmac_h2_module(*, build_dir: str | Path | None = None):
    """Compile and load the unified H2 pure-HIP MMAC PyTorch extension."""
    from torch.utils.cpp_extension import load_inline

    arch = _detect_hcu_arch()
    cuda_src = generate_hip_mmac_h2_source()
    h = hashlib.sha256(f"{arch}:{cuda_src}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_h2_fp16_{h}"
    bdir_str = None
    if build_dir is not None:
        bdir = Path(build_dir) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    extra_inc = [
        str(p)
        for p in (Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"), Path(__file__).resolve().parent)
        if p.is_dir()
    ]
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=cuda_src,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        extra_include_paths=extra_inc,
        build_directory=bdir_str,
        verbose=False,
    )
    return mod.hip_mmac_gemm_fp16, cuda_src


def compose_hip_mmac_h2_module_source() -> str:
    """Emit a standalone zero-wrapper H2 candidate.py module backed by unified pure-HIP MMAC."""
    hip_src = generate_hip_mmac_h2_source()
    return f'''"""Auto-composed zero-wrapper H2 Pure-HIP FP16->FP32->FP16 MMAC backend (BW1000 gfx936).

Unified 5-regime C++ dispatcher with 0 B scratch spill and 0.00% LDS bank conflict:
- Large 2D/tall/wide: 128x128x32 (256T, 2 blk/CU, REG_PF, split-role uint4, warp-shuffle epilogue)
- Medium high-concurrency: 64x64x64 (256T, 4 blk/CU, 64 VGPR, warp-shuffle epilogue)
- Underfilled large-K & odd-K%16: 2-Kernel Split-K + zero-branch BK=16 peel
- Arbitrary non-16-divisible tails: bounds-guarded 64x64x32 fallback
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

HIP_SOURCE = {hip_src!r}

_COMPILED_CACHE = {{}}


def build(m, k, n):
    if any(type(v) is not int or v <= 0 for v in (m, k, n)):
        raise ValueError("m, k, n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    if arch in _COMPILED_CACHE:
        return _COMPILED_CACHE[arch]
    h = hashlib.sha256(f"{{arch}}:{{HIP_SOURCE}}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_mmac_h2_fp16_{{h}}"
    cache_root = os.environ.get("HLK_HIP_CACHE_DIR")
    bdir_str = None
    if cache_root:
        bdir = Path(cache_root) / ext_name
        bdir.mkdir(parents=True, exist_ok=True)
        bdir_str = str(bdir)
    extra_inc = [
        str(p)
        for p in (Path("/srv/shaowenjie-storage/hlk/runtime/sysroot/usr/include"),)
        if p.is_dir()
    ]
    mod = load_inline(
        name=ext_name,
        cpp_sources="void hip_mmac_gemm_fp16(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
        cuda_sources=HIP_SOURCE,
        functions=["hip_mmac_gemm_fp16"],
        extra_cuda_cflags=["-O3", f"--offload-arch={{arch}}"],
        extra_include_paths=extra_inc,
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_mmac_gemm_fp16
    _COMPILED_CACHE[arch] = fn
    return fn
'''


