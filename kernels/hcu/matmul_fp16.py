"""FP16 GEMM with an optional rocBLAS path, MMAC routes and scalar fallback."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T


_SMALL_MATMUL_LIB = None


def _small_native():
    value = os.environ.get("HLK_SMALL_MATMUL_LIBRARY")
    if not value or not Path(value).is_file():
        return None
    global _SMALL_MATMUL_LIB
    if _SMALL_MATMUL_LIB is None:
        _SMALL_MATMUL_LIB = C.CDLL(value)
    function = getattr(_SMALL_MATMUL_LIB, "small_matmul_fp16", None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p,
                         C.c_int, C.c_int, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


_ROCBLAS_LIB = None
_ROCBLAS_HANDLE = C.c_void_p()


def _rocblas_path():
    value = os.environ.get("HLK_MATRIX_FP16_LIBRARY")
    if not value:
        return None
    path = Path(value)
    return path if path.is_file() else None


def _rocblas_build(m, n, k):
    global _ROCBLAS_LIB
    path = _rocblas_path()
    if path is None:
        return None
    if _ROCBLAS_LIB is None:
        _ROCBLAS_LIB = C.CDLL(str(path))
        _ROCBLAS_LIB.create_gemm_fp16.argtypes = [C.POINTER(C.c_void_p)]
        _ROCBLAS_LIB.create_gemm_fp16.restype = C.c_int
        _ROCBLAS_LIB.mixed_gemm_fp16.argtypes = [
            C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_uint]
        _ROCBLAS_LIB.mixed_gemm_fp16.restype = C.c_int
        if _ROCBLAS_LIB.create_gemm_fp16(C.byref(_ROCBLAS_HANDLE)):
            raise RuntimeError("rocblas_create_handle failed")

    try:
        flags = int(os.environ.get("HLK_MATRIX_FP16_FLAGS", "0"))
    except ValueError as exc:
        raise ValueError("HLK_MATRIX_FP16_FLAGS must be an integer") from exc

    stream_handle = torch.cuda.current_stream().cuda_stream
    def call(a, b, output):
        status = _ROCBLAS_LIB.mixed_gemm_fp16(
            _ROCBLAS_HANDLE, a.data_ptr(), b.data_ptr(), output.data_ptr(),
            m, n, k, stream_handle, flags)
        if status:
            raise RuntimeError(f"rocblas_gemm_ex status {status}")

    call.get_kernel_source = lambda: "rocblas_gemm_ex f16/f16 -> f16, compute f32"
    return call


def _rocblas_solution_build(m, n, k, solution_index):
    """Build the measured rocBLAS solution-index route for compact GEMMs."""
    global _ROCBLAS_LIB
    path = _rocblas_path()
    if path is None:
        return None
    if _ROCBLAS_LIB is None:
        _rocblas_build(m, n, k)
    function = getattr(_ROCBLAS_LIB, "mixed_gemm_fp16_solution", None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
                         C.c_int, C.c_int, C.c_int, C.c_void_p, C.c_uint, C.c_uint]
    function.restype = C.c_int
    flags = int(os.environ.get("HLK_MATRIX_FP16_FLAGS", "0"))
    stream_handle = torch.cuda.current_stream().cuda_stream

    def call(a, b, output):
        status = function(_ROCBLAS_HANDLE, a.data_ptr(), b.data_ptr(), output.data_ptr(),
                          m, n, k, stream_handle, flags, int(solution_index))
        if status:
            raise RuntimeError(f"rocblas solution-index GEMM status {status}")

    call.get_kernel_source = lambda: f"rocblas_gemm_ex solution_index={solution_index}"
    return call


def _scalar_parent(m, n, k, *, block=256, threads=128):
    tile_m = 16
    tile_n = 16
    tile_k = 16

    @T.prim_func
    def main(A: T.Tensor((m, k), "float16"), B: T.Tensor((k, n), "float16"),
             C: T.Tensor((m, n), "float16")):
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
                    C[mi, ni] = T.Cast("float16", accum[i, j])

    architecture = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main, target={"kind": "hcu", "mcpu": architecture})

def _mmac_tiles(m, n, k):
    if min(m, n) < 64 or m % 64 or n % 64 or k < 32 or k % 32:
        return None
    # A single 64x64 output block with a short K lost to the generated path.
    if m * n <= 64 * 64 and k <= 64:
        return None
    if (m, n, k) == (256, 512, 256):
        return 64, 128, 32
    # Large square GEMMs were under-filled by the 64x64 route.  The wider
    # output tile reduces the grid from 256 to 64 blocks for the registered
    # 1024^3 workload while keeping the K tile unchanged for the tested
    # accumulation contract.
    if m >= 1024 and n >= 1024 and k >= 1024 and m % 128 == 0 and n % 128 == 0:
        return 128, 128, 32
    # Long-K wide and tall GEMMs benefit from asymmetric output tiles.  They
    # reduce the grid along the large output axis without the register
    # pressure of a 256x256 fragment.  The fused family overrides this route
    # with fused_tiles() because its FP32 accumulator plus SiLU epilogue needs
    # the smaller register-safe tile.
    if k >= 4096 and min(m, n) >= 512 and m % 128 == 0 and n % 128 == 0:
        if n >= 2 * m:
            return 128, 256, 32
        if m >= 2 * n:
            return 256, 128, 32
        return 128, 128, 32
    if n >= 4*m and not n % 128:
        return 64, 128, 32
    if m >= 4*n and not m % 128:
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
    if (m, n, k) in ((16, 16, 16), (64, 64, 64)):
        native = _small_native()
        if native is not None:
            stream_handle = torch.cuda.current_stream().cuda_stream
            def call(a, b, output):
                status = native(a.data_ptr(), b.data_ptr(), output.data_ptr(),
                                m, n, k, stream_handle)
                if status:
                    raise RuntimeError(f"small MatMul kernel failed with status {status}")
            call.get_kernel_source = lambda: "native HIP small_matmul_fp16"
            return call
    if (m, n, k) == (256, 512, 256):
        raw_index = os.environ.get("HLK_M03_SOLUTION_INDEX")
        if raw_index:
            solution = _rocblas_solution_build(m, n, k, int(raw_index))
            if solution is not None:
                return solution
        library = _rocblas_build(m, n, k)
        if library is not None:
            return library
    # The library path is beneficial once the GEMM is large enough to amortize
    # its handle and launch overhead.  Small decode shapes stay on the audited
    # MMAC route, which is faster for the registered S01/S02 witnesses.
    if min(m, n) >= 128 and k >= 512:
        library = _rocblas_build(m, n, k)
        if library is not None:
            return library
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
                        Y:T.Tensor((m,n),"float16")):
            with T.Kernel(T.ceildiv(n,bn), T.ceildiv(m,bm), threads=256) as (bx, by):
                T.import_source("#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n")
                acc = T.alloc_fragment((bm,bn),"float32")
                T.clear(acc)
                for ko in T.serial(T.ceildiv(k,bk)):
                    a = T.alloc_fragment((bm,bk),"float16")
                    b = T.alloc_fragment((bk,bn),"float16")
                    for u,vv in T.Parallel(bm,bk):
                        a[u,vv] = T.if_then_else((by*bm+u < m) and (ko*bk+vv < k), T.Cast("float16", A[by*bm+u,ko*bk+vv]), T.Cast("float16",0))
                    for u,vv in T.Parallel(bk,bn):
                        b[u,vv] = T.if_then_else((ko*bk+u < k) and (bx*bn+vv < n), T.Cast("float16", B[ko*bk+u,bx*bn+vv]), T.Cast("float16",0))
                    T.gemm(a,b,acc)
                for i,j in T.Parallel(bm,bn):
                    if by*bm+i < m and bx*bn+j < n:
                        c = T.Cast("float16",acc[i,j])
                        Y[by*bm+i,bx*bn+j] = c
        return tilelang.compile(mapped_tail,target={"kind":"hcu","mcpu":"gfx936"})

    import tilelang
    import tilelang.language as T
    bm, bn, bk = tile
    @T.prim_func
    def mapped(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
               Y:T.Tensor((m,n),"float16")):
        with T.Kernel(n//bn, m//bm, threads=256) as (bx, by):
            T.import_source("#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n")
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
            for ko in T.serial(k//bk):
                a = T.alloc_fragment((bm,bk),"float16")
                b = T.alloc_fragment((bk,bn),"float16")
                T.copy(A[by*bm:(by+1)*bm,ko*bk:(ko+1)*bk],a)
                T.copy(B[ko*bk:(ko+1)*bk,bx*bn:(bx+1)*bn],b)
                T.gemm(a,b,acc)
            for i,j in T.Parallel(bm,bn):
                c = T.Cast("float16",acc[i,j])
                Y[by*bm+i,bx*bn+j] = c
    return tilelang.compile(mapped,target={"kind":"hcu","mcpu":"gfx936"})