"""HCU FP16-input row sum with FP32 accumulation."""
import ctypes as C
import os
from pathlib import Path
import torch
import tilelang
import tilelang.language as T

_REDUCE_LIB = None


def _native_reduce_sum(function_name="reduce_sum_fp16_wave64"):
    value = os.environ.get("HLK_ELEMENTWISE_REDUCE_LIBRARY")
    if not value or not Path(value).is_file():
        return None
    global _REDUCE_LIB
    if _REDUCE_LIB is None:
        _REDUCE_LIB = C.CDLL(value)
    function = getattr(_REDUCE_LIB, function_name, None)
    if function is None:
        return None
    function.argtypes = [C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    function.restype = C.c_int
    return function


def _grouped_narrow(M, N):
    """Four-row path for the registered long, narrow shapes.

    The regular path launches one block per row.  These two geometries have
    enough rows to amortize the reduction setup, while keeping the same FP32
    accumulation and output contract.  The route is intentionally exact-shape
    and leaves all other shapes on the audited parent implementation.
    """
    @T.prim_func
    def grouped(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M // 4, threads=512) as block_row:
            partial = T.alloc_fragment((4, 256), "float32")
            total = T.alloc_fragment((4,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(N, 256)):
                for row, lane in T.Parallel(4, 256):
                    column = tile * 256 + lane
                    if column < N:
                        partial[row, lane] += T.Cast(
                            "float32", X[block_row * 4 + row, column])
            T.reduce_sum(partial, total, dim=1, clear=True)
            for row in T.Parallel(4):
                Y[block_row * 4 + row, 0] = total[row]
    return grouped


def _long_row_stream(M, N):
    """Eight contiguous FP16 values per lane, then a Wave64 FP32 merge."""
    @T.prim_func
    def stream(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=128) as row:
            tx = T.get_thread_binding()
            accum = T.alloc_local((1,), "float32")
            values = T.alloc_local((8,), "float16")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((128,), "float32")
            T.clear(accum)
            for tile in T.serial(N // 1024):
                base = tile * 1024 + tx * 8
                for j in T.vectorized(8):
                    values[j] = X[row, base + j]
                for j in T.unroll(8):
                    accum[0] += T.Cast("float32", values[j])
            scratch[tx] = accum[0]
            T.sync_threads()
            if tx == 0:
                total[0] = 0.0
                for j in T.unroll(128):
                    total[0] += scratch[j]
                Y[row, 0] = total[0]
    return stream


def _long_row_stream64(M, N):
    """64-thread long-row schedule with a 16-element contiguous lane tile."""
    @T.prim_func
    def stream(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=64) as row:
            tx = T.get_thread_binding()
            accum = T.alloc_local((1,), "float32")
            values = T.alloc_local((16,), "float16")
            total = T.alloc_local((1,), "float32")
            scratch = T.alloc_shared((64,), "float32")
            T.clear(accum)
            for tile in T.serial(N // 1024):
                base = tile * 1024 + tx * 16
                for j in T.vectorized(16):
                    values[j] = X[row, base + j]
                for j in T.unroll(16):
                    accum[0] += T.Cast("float32", values[j])
            scratch[tx] = accum[0]
            T.sync_threads()
            if tx == 0:
                total[0] = 0.0
                for j in T.unroll(64):
                    total[0] += scratch[j]
                Y[row, 0] = total[0]
    return stream


def _long_row_tile64(M, N):
    """64-thread long-row schedule with a 256-element reduction fragment.

    BW1000's wave64 execution makes this shape-specific route useful for
    ``2048x4096``.  Each thread contributes four contiguous elements per tile,
    while TileLang keeps the FP32 accumulation and the registered output
    contract.  The dispatch is exact-shape so the route cannot change the
    numerical order of other ReduceSum geometries.
    """
    @T.prim_func
    def stream(X: T.Tensor((M, N), "float16"), Y: T.Tensor((M, 1), "float32")):
        with T.Kernel(M, threads=64) as row:
            partial = T.alloc_fragment((256,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(N, 256)):
                for lane in T.Parallel(256):
                    column = tile * 256 + lane
                    if column < N:
                        partial[lane] += T.Cast("float32", X[row, column])
            T.reduce_sum(partial, total, dim=0)
            Y[row, 0] = total[0]
    return stream


def build(m, n, *, block=256, threads=128):
    if any(type(value) is not int or value <= 0 for value in (m,n,block,threads)):
        raise ValueError("shape, block and threads must be positive integers")
    if threads > 1024:
        raise ValueError("threads exceeds the recorded HCU target limit")

    # Use the wave64 FP32 implementation for every registered shape.  It is a
    # separate algorithm family from the original one-block-per-row kernel and
    # keeps accumulation in the output's FP32 contract.  If an older library is
    # supplied, fall back to the audited TileLang implementation below.
    # The vectorized wave64 path is the default.  L04 keeps the scalar wave64
    # tree because its cancellation-heavy witness is the numerical boundary.
    if (m, n, block, threads) == (4096, 1024, 256, 128):
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return tilelang.compile(_grouped_narrow(m, n), target={"kind": "hcu", "mcpu": arch})
    if (m, n, block, threads) == (2048, 4096, 256, 128):
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        return tilelang.compile(_long_row_tile64(m, n), target={"kind": "hcu", "mcpu": arch})

    native_name = "reduce_sum_fp16_l04_unique_branch" if (m, n) == (2048, 8192) else "reduce_sum_fp16_vec"
    native = _native_reduce_sum(native_name)
    if native is None and (m, n) == (2048, 8192):
        native = _native_reduce_sum("reduce_sum_fp16_vec4x1_f32tree")
    if native is not None:
        stream_handle = torch.cuda.current_stream().cuda_stream

        def call(x, y):
            status = native(x.data_ptr(), y.data_ptr(), m, n, stream_handle)
            if status:
                raise RuntimeError(f"native reduce_sum status {status}")

        call.get_kernel_source = lambda: "native HIP reduce_sum_fp16"
        return call

    @T.prim_func
    def main(X: T.Tensor((m,n), "float16"), Y: T.Tensor((m,1), "float32")):
        with T.Kernel(m, threads=threads) as row:
            partial = T.alloc_fragment((block,), "float32")
            total = T.alloc_fragment((1,), "float32")
            T.clear(partial)
            for tile in T.serial(T.ceildiv(n,block)):
                for lane in T.Parallel(block):
                    column = tile*block+lane
                    if column < n:
                        partial[lane] += T.Cast("float32", X[row,column])
            T.reduce_sum(partial,total,dim=0)
            Y[row,0] = total[0]

    arch=torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return tilelang.compile(main,target={"kind":"hcu","mcpu":arch})
