"""Independent sealed recovery only. No search, task catalogue or timing input."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import re

from optimization.hip_multishape import HIPLaunchSpec, HIPRegimeVariant


def cyclic_order(base):
    """Rotate a dense serial dot by the output wave. All terms still occur exactly once."""
    src = base.hip_source
    loop = re.compile(r"for \(size_t k = 0; k < depth; \+\+k\) \{\s*"
                      r"(acc \+= hlk_f16_to_f32\(\w+\[row \* depth \+ k\]\) \* "
                      r"hlk_f16_to_f32\(\w+\[k \* cols \+ col\]\);)\s*\}")
    match = loop.search(src)
    if not match or len(loop.findall(src))!=1:
        return None
    body = """const size_t start = (col / warpSize * warpSize) % depth;
    for (size_t i = 0; i < depth; ++i) {
        const size_t k = i+start < depth ? i+start : i+start-depth;
        """ + match[1] + """
    }"""
    return replace(base, hip_source=src[:match.start()]+body+src[match.end():],
                   regime_id="__numeric__", primitive_id="cyclic_order",parent_regime_source=base.source_sha256)


def parallel_order(base, abi):
    """Retile a recognized serial dot, keeping the contract's own scalar epilogue.

    Only a complete K tile range is permuted. A partial last tile always remains
    the masked last tile. BN spans one wave of columns, matching cyclic_order.
    """
    from optimization.hip_gfx936_library import make_mmac_gemm_kmaj_hip
    if not cyclic_order(base):
        return None
    src = base.hip_source
    tail = src.split("for (size_t k = 0; k < depth; ++k) {",1)[1].split("}",1)[1].strip()
    if not tail.endswith("}") or "output[row * cols + col]" not in tail:
        return None
    symbol = "forge_parallel_order"
    tile = make_mmac_gemm_kmaj_hip(symbol=symbol, bn=64, precision="f32_mmac", fused_epilogue="plain")
    body = tile.hip_source.split(") {\n    constexpr int BM",1)
    if len(body)!=2:
        return None
    code = abi.expected_signature(symbol)+" {\n    constexpr int BM"+body[1]
    store = "output[static_cast<size_t>(gm) * static_cast<size_t>(HIP_DIM_N) + gn] = hlk_f32_to_f16_rn(acc[ti][tj][i]);"
    if code.count(store)!=2 or code.count("const int k0 = kt * BK;")!=1 or code.count("load_tile_masked(0, kt * BK);")!=1:
        return None
    names = {"acc":"acc[ti][tj][i]", "row":"static_cast<size_t>(gm)", "col":"gn", "cols":"HIP_DIM_N"}
    epilogue = re.sub(r"\b(acc|row|col|cols)\b",lambda m:names[m[0]],tail[:-1].strip())
    code = code.replace(store, epilogue)
    offset = """    auto tile_offset = [&](int kt) {
        if (HIP_DIM_K % BK != 0) return kt * BK;
        const int start = (n0 / warpSize * warpSize) % HIP_DIM_K;
        const int k = kt * BK;
        return k >= HIP_DIM_K - start ? k - (HIP_DIM_K - start) : k + start;
    };
"""
    code = code.replace("const int k0 = kt * BK;", "const int k0 = tile_offset(kt);")
    code = code.replace("load_tile_masked(0, kt * BK);", "load_tile_masked(0, tile_offset(kt));")
    code = code.replace("    int kt_tail_start = kt_start;",offset+"    int kt_tail_start = kt_start;")
    return HIPRegimeVariant("__parallel__",code,tile.launch_spec,"parallel_cyclic_order",base.source_sha256,0)


def _fold(name, expr, maximum):
    # Reduce in two stages with O(waves) shared storage, independent of row length.
    identity = "-INFINITY" if maximum else "0.0f"
    combine = "hi = fmaxf(hi, value);" if maximum else """
            const float total = hi + value;
            const float part = total - hi;
            lo += (hi - (total - part)) + (value - part);
            hi = total;"""
    return f"""
    float {name};
    {{
        float hi = {identity}, lo = 0.0f;
        auto absorb = [&](float value) {{ {combine} }};
        for (size_t j = tid; j < HIP_DIM_1; j += blockDim.x) {{
            absorb({expr});
        }}
        auto merge = [&]() {{
            #pragma unroll
            for (int d = 32; d; d >>= 1) {{
                const float other = __shfl_down(hi,d,64);
                const float residual = __shfl_down(lo,d,64);
                absorb(other);
                lo += residual;
            }}
        }};
        merge();
        if ((tid & 63) == 0) shared[tid >> 6] = make_float2(hi,lo);
        __syncthreads();
        if (tid < 64) {{
            const float2 pair = tid < 4 ? shared[tid] : make_float2({identity},0.0f);
            hi = pair.x;
            lo = pair.y;
            merge();
            if (tid == 0) combined = make_float2(hi,lo);
        }}
        __syncthreads();
        {name} = combined.x + combined.y;
        __syncthreads();
    }}
"""


def _lower(graph, abi):
    """Lower only a closed DAG of FP32 maps and last-axis keepdim folds."""
    import torch
    aten = torch.ops.aten
    unary = {aten.exp.default:"expf", aten.log.default:"logf", aten.neg.default:"-",
             aten.sqrt.default:"sqrtf", aten.abs.default:"fabsf"}
    binary = {aten.add.Tensor:"+", aten.sub.Tensor:"-", aten.mul.Tensor:"*", aten.div.Tensor:"/"}
    inp, out = abi.args
    expressions, folds = {}, []
    for node in graph.graph.nodes:
        args = node.args
        if node.op=="placeholder":
            expressions[node] = f"hlk_f16_to_f32({inp.name}[base+j])"
            continue
        if node.op=="output":
            value = args[0]
            if not folds or value not in expressions:
                return None
            result = expressions[value]
            if out.dtype=="float16":
                result = f"hlk_f32_to_f16_rn({result})"
            if out.ndim==1 or value.meta["val"].shape[-1]==1:
                if "base+j" in result:
                    return None
                store = f"if (!tid) {out.name}[row] = {result};"
            else:
                store = f"for (size_t j=tid; j<HIP_DIM_1; j+=blockDim.x) {out.name}[base+j] = {result};"
            return "".join(folds)+store
        if node.op!="call_function" or not args or args[0] not in expressions:
            return None
        op, left = node.target, expressions[args[0]]
        if op==aten._to_copy.default:
            if node.kwargs.get("dtype")==torch.float16 and any(n.op!="output" for n in node.users):
                return None
            if node.kwargs.get("dtype") not in (torch.float16,torch.float32):
                return None
            expressions[node] = left
        elif node.meta["val"].dtype!=torch.float32:
            return None
        elif op in unary:
            expressions[node] = f"{unary[op]}({left})"
        elif op in binary and args[1] in expressions and node.kwargs.get("alpha",1)==1:
            expressions[node] = f"({left} {binary[op]} {expressions[args[1]]})"
        elif op in (aten.amax.default,aten.sum.dim_IntList) and len(args)==3 and args[2] and list(args[1]) in ([-1],[1]):
            name = f"partial{len(folds)}"
            folds.append(_fold(name,left,op==aten.amax.default))
            expressions[node] = name
        else:
            return None
    return None


@lru_cache(maxsize=64)
def stream_variant(abi, reference):
    """Trace a public mathematical contract on CPU. Unsupported graphs keep their verified paths."""
    if (len(abi.axes)!=2 or len(abi.args)!=2 or abi.args[0].ndim!=2
            or abi.args[0].dtype!="float16" or abi.args[1].dtype not in ("float16","float32")):
        return None
    import torch
    from torch._decomp import get_decompositions
    from torch.fx.experimental.proxy_tensor import make_fx
    # Use PyTorch's own decomposition of composite primitives. The emitter only sees maps/folds.
    table = get_decompositions([torch.ops.aten._softmax,torch.ops.aten._log_softmax])
    try:
        with torch.inference_mode(False):
            graph = make_fx(reference,decomposition_table=table)(torch.zeros((3,7),dtype=torch.float16))
            body = _lower(graph,abi)
    except (TypeError, RuntimeError, KeyError, IndexError, ValueError, AttributeError):
        return None
    if not body:
        return None
    symbol = "forge_stream"
    src = abi.expected_signature(symbol)+""" {
    const size_t row = blockIdx.x;
    const size_t base = row * HIP_DIM_1;
    const int tid = threadIdx.x;
    __shared__ float2 shared[4];
    __shared__ float2 combined;
""" + body + "\n}"
    return HIPRegimeVariant("__stream__",src,HIPLaunchSpec(symbol,(256,1,1),("HIP_DIM_0","1","1")),
                            "compensated_map_fold",abi.task_hash,0)
