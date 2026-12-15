"""Auto-composed zero-wrapper HIP-Direct FP32 ReduceSum kernel (BW1000 gfx936).

Uses 16-byte alignment peeling + 128-bit float4 global vector loads + wave64
__shfl_xor hardware reduction with pure C++ shape dispatch (zero Python wrapper).
"""
import hashlib
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

HIP_SOURCE = '#include <hip/hip_runtime.h>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <cstdint>\n\nnamespace {\n\n__device__ __forceinline__ float wave64_reduce_sum(float val) {\n    val += __shfl_xor(val, 32, 64);\n    val += __shfl_xor(val, 16, 64);\n    val += __shfl_xor(val, 8, 64);\n    val += __shfl_xor(val, 4, 64);\n    val += __shfl_xor(val, 2, 64);\n    val += __shfl_xor(val, 1, 64);\n    return val;\n}\n\ntemplate <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>\n__global__ __launch_bounds__(BLOCK_THREADS)\nvoid hip_reduce_sum_fp32_kernel(\n    const float* __restrict__ X,\n    float* __restrict__ Y,\n    int64_t m,\n    int64_t n\n) {\n    const int64_t row = static_cast<int64_t>(blockIdx.x);\n    if (row >= m) return;\n\n    const float* __restrict__ row_ptr = X + row * n;\n    const int tid = static_cast<int>(threadIdx.x);\n\n    float acc0 = 0.0f;\n    float acc1 = 0.0f;\n    float acc2 = 0.0f;\n    float acc3 = 0.0f;\n\n    if constexpr (USE_VEC4) {\n        // Peel leading scalar elements until 16-byte aligned for legal float4 loads\n        const uintptr_t addr = reinterpret_cast<uintptr_t>(row_ptr);\n        const int64_t misalign_floats = static_cast<int64_t>((addr & 15u) >> 2);\n        const int64_t lead = (misalign_floats == 0) ? 0 : (4 - misalign_floats);\n        const int64_t safe_lead = (lead < n) ? lead : n;\n\n        if (tid < safe_lead) {\n            acc0 += row_ptr[tid];\n        }\n\n        const float* __restrict__ aligned_ptr = row_ptr + safe_lead;\n        const int64_t rem = n - safe_lead;\n        const int64_t vec_count = rem >> 2;\n        const float4* __restrict__ vec_ptr = reinterpret_cast<const float4*>(aligned_ptr);\n\n        if constexpr (UNROLL_VEC4 == 1) {\n            for (int64_t i = tid; i < vec_count; i += BLOCK_THREADS) {\n                const float4 v = vec_ptr[i];\n                acc0 += v.x;\n                acc1 += v.y;\n                acc2 += v.z;\n                acc3 += v.w;\n            }\n        } else {\n            const int64_t stride = static_cast<int64_t>(BLOCK_THREADS) * UNROLL_VEC4;\n            int64_t base = tid;\n            const int64_t limit = vec_count - (stride - BLOCK_THREADS);\n            for (; base < limit; base += stride) {\n                #pragma unroll\n                for (int u = 0; u < UNROLL_VEC4; ++u) {\n                    const float4 v = vec_ptr[base + static_cast<int64_t>(u) * BLOCK_THREADS];\n                    acc0 += v.x;\n                    acc1 += v.y;\n                    acc2 += v.z;\n                    acc3 += v.w;\n                }\n            }\n            for (; base < vec_count; base += BLOCK_THREADS) {\n                const float4 v = vec_ptr[base];\n                acc0 += v.x;\n                acc1 += v.y;\n                acc2 += v.z;\n                acc3 += v.w;\n            }\n        }\n\n        const int64_t tail_start = safe_lead + (vec_count << 2);\n        const int64_t tail_idx = tail_start + tid;\n        if (tail_idx < n) {\n            acc0 += row_ptr[tail_idx];\n        }\n    } else {\n        for (int64_t col = tid; col < n; col += BLOCK_THREADS) {\n            acc0 += row_ptr[col];\n        }\n    }\n\n    float sum = (acc0 + acc1) + (acc2 + acc3);\n    sum = wave64_reduce_sum(sum);\n\n    if constexpr (BLOCK_THREADS <= 64) {\n        if (tid == 0) {\n            Y[row] = sum;\n        }\n    } else {\n        constexpr int NUM_WAVES = BLOCK_THREADS / 64;\n        __shared__ float smem[NUM_WAVES];\n        const int lane = tid & 63;\n        const int wid = tid >> 6;\n        if (lane == 0) {\n            smem[wid] = sum;\n        }\n        __syncthreads();\n        if (wid == 0) {\n            float wval = (lane < NUM_WAVES) ? smem[lane] : 0.0f;\n            wval = wave64_reduce_sum(wval);\n            if (lane == 0) {\n                Y[row] = wval;\n            }\n        }\n    }\n}\n\ntemplate <int BLOCK_THREADS, int UNROLL_VEC4, bool USE_VEC4>\ninline void launch_cfg(const float* x_ptr, float* y_ptr, int64_t m, int64_t n, hipStream_t stream) {\n    dim3 grid(static_cast<unsigned int>(m));\n    dim3 block(static_cast<unsigned int>(BLOCK_THREADS));\n    hipLaunchKernelGGL(\n        (hip_reduce_sum_fp32_kernel<BLOCK_THREADS, UNROLL_VEC4, USE_VEC4>),\n        grid, block, 0, stream, x_ptr, y_ptr, m, n\n    );\n}\n\n}  // namespace\n\nvoid hip_reduce_sum_fp32(torch::Tensor X, torch::Tensor Y) {\n    TORCH_CHECK(X.is_cuda() && Y.is_cuda(), "X and Y must be CUDA/HCU tensors");\n    TORCH_CHECK(X.scalar_type() == torch::kFloat32 && Y.scalar_type() == torch::kFloat32, "FP32 required");\n    TORCH_CHECK(X.is_contiguous() && Y.is_contiguous(), "Contiguous tensors required");\n    const int64_t m = X.size(0);\n    const int64_t n = X.size(1);\n    const float* x_ptr = X.data_ptr<float>();\n    float* y_ptr = Y.data_ptr<float>();\n    hipStream_t stream = at::cuda::getCurrentCUDAStream();\n\n    if (n <= 512) {\n        launch_cfg<64, 1, true>(x_ptr, y_ptr, m, n, stream);\n    } else if (m < 80) {\n        if (n >= 8192) {\n            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);\n        } else {\n            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);\n        }\n    } else {\n        if (n >= 8192) {\n            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);\n        } else {\n            launch_cfg<1024, 4, true>(x_ptr, y_ptr, m, n, stream);\n        }\n    }\n}\n'

_COMPILED_CACHE = {}


def build(m, n, *, block=256, threads=128):
    if type(m) is not int or type(n) is not int or m <= 0 or n <= 0:
        raise ValueError("m and n must be positive integers")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    if arch in _COMPILED_CACHE:
        return _COMPILED_CACHE[arch]
    h = hashlib.sha256(f"{arch}:{HIP_SOURCE}".encode("utf-8")).hexdigest()[:12]
    ext_name = f"hip_reduce_sum_fp32_{h}"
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
        extra_cuda_cflags=["-O3", f"--offload-arch={arch}"],
        build_directory=bdir_str,
        verbose=False,
    )
    fn = mod.hip_reduce_sum_fp32
    _COMPILED_CACHE[arch] = fn
    return fn
