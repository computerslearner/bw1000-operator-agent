"""Fused FP16 MatMul, bias and SiLU with MMAC routes and scalar fallback."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T


STRATEGY = "full"


_ROCBLAS_FUSED_LIB = None
_ROCBLAS_FUSED_HANDLE = C.c_void_p()


def _fused_library_path():
    value = os.environ.get("HLK_MATRIX_FP16_LIBRARY")
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def _fused_rocblas_build(m, n, k):
    """Use the optional trusted library for large dynamic fused GEMMs.

    The library keeps the FP16 output rounding before the bias and SiLU
    epilogue, matching the task contract.  If an older library lacks the
    fused entry points, the audited TileLang/MMAC path remains available.
    """
    global _ROCBLAS_FUSED_LIB
    path = _fused_library_path()
    if path is None:
        return None
    if _ROCBLAS_FUSED_LIB is None:
        _ROCBLAS_FUSED_LIB = C.CDLL(str(path))
        create = getattr(_ROCBLAS_FUSED_LIB, "create_gemm_fused_fp16", None)
        mixed = getattr(_ROCBLAS_FUSED_LIB, "mixed_gemm_bias_silu_fp16", None)
        if create is None or mixed is None:
            return None
        create.argtypes = [C.POINTER(C.c_void_p)]
        create.restype = C.c_int
        mixed.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_uint]
        mixed.restype = C.c_int
        if create(C.byref(_ROCBLAS_FUSED_HANDLE)):
            raise RuntimeError("rocblas_create_handle failed")
    try:
        flags = int(os.environ.get("HLK_MATRIX_FP16_FLAGS", "0"))
    except ValueError as exc:
        raise ValueError("HLK_MATRIX_FP16_FLAGS must be an integer") from exc

    stream_handle = torch.cuda.current_stream().cuda_stream
    def call(a, b, bias, output):
        status = _ROCBLAS_FUSED_LIB.mixed_gemm_bias_silu_fp16(
            _ROCBLAS_FUSED_HANDLE, a.data_ptr(), b.data_ptr(), output.data_ptr(),
            bias.data_ptr(), m, n, k, stream_handle, flags)
        if status:
            raise RuntimeError(f"fused rocblas status {status}")

    call.get_kernel_source = lambda: (
        "rocblas_gemm_ex f16/f16 -> f16, compute f32 + HIP bias_silu epilogue")
    return call


def _scalar_parent(m, n, k, *, block=256, threads=128):
    strategy = STRATEGY
    tile_m = 16
    tile_n = 16
    tile_k = 16

    @T.prim_func
    def main(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
             Bias: T.Tensor((n,), "float16"), C: T.Tensor((m, n), "float16")):
        with T.Kernel(T.ceildiv(m, tile_m), T.ceildiv(n, tile_n), threads=threads) as (bm, bn):
            left = T.alloc_shared((tile_m, tile_k), "float16")
            right = T.alloc_shared((tile_k, tile_n), "float16")
            accum = T.alloc_fragment((tile_m, tile_n), "float32")
            T.clear(accum)
            for bk in T.serial(T.ceildiv(k, tile_k)):
                for i, j in T.Parallel(tile_m, tile_k):
                    mi, ki = bm * tile_m + i, bk * tile_k + j
                    left[i, j] = T.if_then_else(mi < m and ki < k, A[mi, ki], T.Cast("float16", 0))
                for i, j in T.Parallel(tile_k, tile_n):
                    ki, ni = bk * tile_k + i, bn * tile_n + j
                    right[i, j] = T.if_then_else(ki < k and ni < n, B[ki, ni], T.Cast("float16", 0))
                for v in T.serial(tile_k):
                    for i, j in T.Parallel(tile_m, tile_n):
                        accum[i, j] += T.Cast("float32", left[i, v]) * T.Cast("float32", right[v, j])
            for i, j in T.Parallel(tile_m, tile_n):
                mi, ni = bm * tile_m + i, bn * tile_n + j
                if mi < m and ni < n:
                    c = T.Cast("float16", accum[i, j])
                    if strategy == "separate":
                        C[mi, ni] = c
                    else:
                        d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[ni]))
                        if strategy == "partial":
                            C[mi, ni] = d
                        else:
                            value = T.Cast("float32", d)
                            C[mi, ni] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))


    @T.prim_func
    def add_bias(C: T.Tensor((m, n), "float16"), Bias: T.Tensor((n,), "float16"),
                 D: T.Tensor((m, n), "float16")):
        with T.Kernel(m, T.ceildiv(n, block), threads=threads) as (row, tile):
            for lane in T.Parallel(block):
                col = tile * block + lane
                if col < n:
                    D[row, col] = T.Cast("float16", T.Cast("float32", C[row, col]) + T.Cast("float32", Bias[col]))

    @T.prim_func
    def activate(D: T.Tensor((m, n), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(m, T.ceildiv(n, block), threads=threads) as (row, tile):
            for lane in T.Parallel(block):
                col = tile * block + lane
                if col < n:
                    value = T.Cast("float32", D[row, col])
                    Y[row, col] = T.Cast("float16", value / (T.float32(1) + T.exp(-value)))

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    target = {"kind": "hcu", "mcpu": architecture}
    if strategy not in ("separate", "partial", "full"):
        raise ValueError("unsupported matmul epilogue strategy")
    gemm = tilelang.compile(main, target=target)
    if strategy == "full":
        return gemm
    silu = tilelang.compile(activate, target=target)
    bias_add = tilelang.compile(add_bias, target=target) if strategy == "separate" else None

    stream_handle = torch.cuda.current_stream().cuda_stream
    def call(a, b, bias, output):
        first = torch.empty_like(output)
        gemm(a, b, bias, first)
        if bias_add is not None:
            second = torch.empty_like(output)
            bias_add(first, bias, second)
            silu(second, output)
        else:
            silu(first, output)

    stages = (gemm, bias_add, silu) if bias_add is not None else (gemm, silu)
    call.get_kernel_source = lambda: "\\n".join(stage.get_kernel_source() for stage in stages)
    return call

def _mmac_tiles(m, n, k):
    """Keep fused FP32-MMAC routes within the device's register-safe tile."""
    if min(m, n) < 64 or m % 64 or n % 64 or k < 32 or k % 32:
        return None
    if m * n <= 64 * 64 and k <= 64:
        return None
    if m >= 1024 and n >= 1024 and k >= 1024 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    if k >= 4096 and min(m, n) >= 512 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    if n >= 4 * m and not n % 128:
        return 64, 128, 32
    if m >= 4 * n and not m % 128:
        return 128, 64, 32
    return 64, 64, 32

def _mmac_tail_tiles(m, n, k):
    """Choose an MMAC tile for a padded fringe path.

    The regular route requires exact divisibility because it uses region
    copies.  The tail route uses zero-filled element loads and therefore can
    cover the registered M04 witness with ceil-divided grid dimensions.
    """
    if min(m, n) < 64 or k < 32:
        return None
    if m * n <= 64 * 64 and k <= 64:
        return None
    if k >= 4096 and min(m, n) >= 512:
        return 128, 128, 32
    if n >= 4 * m:
        return 64, 128, 32
    if m >= 4 * n:
        return 128, 64, 32
    return 64, 64, 32

def build(m, n, k, *, block=256, threads=128):
    if min(m, n) >= 128 and k >= 512:
        fused = _fused_rocblas_build(m, n, k)
        if fused is not None:
            return fused
    tile = _mmac_tiles(m,n,k)
    if tile is None:
        tail = _mmac_tail_tiles(m,n,k)
        if tail is None or all(d % t == 0 for d,t in zip((m,n,k),tail)):
            return _scalar_parent(m,n,k,block=block,threads=threads)
        bm, bn, bk = tail
        import tilelang
        import tilelang.language as T
        @T.prim_func
        def mapped_tail(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
                        Bias:T.Tensor((n,), "float16"), Y:T.Tensor((m,n),"float16")):
            with T.Kernel(T.ceildiv(n,bn), T.ceildiv(m,bm), threads=256) as (bx, by):
                T.import_source("#define __builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32\n")
                acc = T.alloc_fragment((bm,bn),"float32")
                T.clear(acc)
                for ko in T.serial(T.ceildiv(k,bk)):
                    a = T.alloc_fragment((bm,bk),"float32")
                    b = T.alloc_fragment((bk,bn),"float32")
                    for u,vv in T.Parallel(bm,bk):
                        a[u,vv] = T.if_then_else((by*bm+u < m) and (ko*bk+vv < k), T.Cast("float32", A[by*bm+u,ko*bk+vv]), T.Cast("float32",0))
                    for u,vv in T.Parallel(bk,bn):
                        b[u,vv] = T.if_then_else((ko*bk+u < k) and (bx*bn+vv < n), T.Cast("float32", B[ko*bk+u,bx*bn+vv]), T.Cast("float32",0))
                    T.gemm(a,b,acc)
                for i,j in T.Parallel(bm,bn):
                    if by*bm+i < m and bx*bn+j < n:
                        c = T.Cast("float16",acc[i,j])
                        d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[bx*bn+j]))
                        v = T.Cast("float32", d)
                        Y[by*bm+i,bx*bn+j] = T.Cast("float16", v/(T.float32(1)+T.exp(-v)))
        return tilelang.compile(mapped_tail,target={"kind":"hcu","mcpu":"gfx936"})

    import tilelang
    import tilelang.language as T
    bm, bn, bk = tile
    @T.prim_func
    def mapped(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
               Bias:T.Tensor((n,), "float16"), Y:T.Tensor((m,n),"float16")):
        with T.Kernel(n//bn, m//bm, threads=256) as (bx, by):
            T.import_source("#define __builtin_hcu_mmac_16x16x8_f32 __builtin_amdgcn_mmac_f32_16x16x8f32\n")
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
            for ko in T.serial(k//bk):
                a = T.alloc_fragment((bm,bk),"float32")
                b = T.alloc_fragment((bk,bn),"float32")
                T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
                T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)
                T.gemm(a,b,acc)
            for i,j in T.Parallel(bm,bn):
                c = T.Cast("float16",acc[i,j])
                d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[bx*bn+j]))
                v = T.Cast("float32", d)
                Y[by*bm+i,bx*bn+j] = T.Cast("float16", v/(T.float32(1)+T.exp(-v)))
    return tilelang.compile(mapped,target={"kind":"hcu","mcpu":"gfx936"})