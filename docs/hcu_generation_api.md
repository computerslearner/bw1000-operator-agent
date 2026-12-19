# HCU source generation API facts

This file is API context, not a solution for any task. Numerical semantics and axes come only from the bound task.
Installed TileLang 0.1.12+28bb2c7e, target kind hcu, mcpu from torch.cuda.get_device_properties(0).gcnArchName.split(":")[0].
Use import torch, import tilelang, import tilelang.language as T; torch is for target discovery and empty workspace metadata only.
Use @T.prim_func, explicit T.Tensor((dims...), "float16"/"float32"), with T.Kernel(grid..., threads=threads), T.Parallel and T.serial. `T.Parallel` is an iterator and must be written as a `for` loop with explicit IR bindings, for example `for i, j in T.Parallel(BM, BN):`. Do not use `with T.Parallel(...)`. Names such as `i`, `j`, `tx` and `lane` are bound only by the loop target that introduces them.
build returns a compiled callable accepting (*inputs, output). Output belongs to caller. No torch arithmetic/library reference fallback.
T.alloc_fragment(shape, dtype), T.alloc_shared(shape,dtype), T.clear(buffer), T.copy(source_region,destination). A Python numeric literal cannot serve as the source of a region copy. Use the constant in a scalar expression or initialize a buffer with T.fill(buffer,value). `T.alloc_fragment`, `T.alloc_shared`, `T.clear` and `T.fill` are whole-tile operations. Allocate and initialize a tile outside an elementwise `T.Parallel` body.
T.reduce_sum(src,dst,dim=axis,clear=True), T.reduce_max(src,dst,dim=axis,clear=True) are reduction forms. T.max(a,b) is scalar max.
FP32 intermediates require explicit T.Cast("float32", input), with explicit FP16 cast at each contract rounding boundary.
PrimFunc scalar assignments are lexical immutable bindings: keep row/col and intermediate values in their defining region. Mutable accumulators require T.alloc_var/fragment and supported updates.
Do not invent scalar variable names or use a loop-local binding outside that loop.
Tail masks and initialized padding are required when dimensions are not multiples of a tile.
T.gemm may select matrix intrinsics. Installed HCU codegen emits old __builtin_hcu_mmac_f32_16x16x16_f16 while clang registers __builtin_amdgcn_mmac_f32_16x16x16f16.
A scoped T.import_source("#define __builtin_hcu_mmac_f32_16x16x16_f16 __builtin_amdgcn_mmac_f32_16x16x16f16\n") was independently compiled/run on gfx936 (matrix_path04); vendor source is unchanged. This is API compatibility only, not numerical conformance.
Do not use unavailable CUDA-only target/features. Passing a small matrix or accumulation witness does not prove a full task.
Do not infer saturation, occupancy, or a good tile from names; this task values correctness and executable code, not speed.
End every complete generated module with the exact comment # END_GENERATED_MODULE. The parser rejects missing marker, truncation, syntax errors and placeholders.
