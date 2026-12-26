"""Run only inside the candidate compiler container; stdout is untrusted data."""
import base64
import json
import os
import sys
import struct
from pathlib import Path


def device_image(data):
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    if not data.startswith(magic):
        return data
    cursor = len(magic) + 8
    count, = struct.unpack_from("<Q",data,len(magic))
    for _ in range(min(count,32)):
        offset,size,length = struct.unpack_from("<QQQ",data,cursor)
        cursor += 24
        name = data[cursor:cursor+length]
        cursor += length
        if name == b"hipv4-amdgcn-amd-amdhsa--gfx936" and offset+size <= len(data):
            return data[offset:offset+size]
    raise ValueError("DTK bundle has no gfx936 code object")


def export(request):
    import torch
    import tilelang
    from torch.utils._python_dispatch import TorchDispatchMode
    import tvm_ffi
    from runner.compiler import load_candidate

    class WorkspaceTrace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func not in (torch.ops.aten.empty_like.default, torch.ops.aten.empty.memory_format):
                raise ValueError(f"host tensor operation has no device launch descriptor: {func}")
            return func(*args,**(kwargs or {}))

    compile_kernel = tilelang.compile
    callback = tvm_ffi.get_global_func("tilelang_callback_hcu_compile")
    binaries = []
    def capture_binary(*args):
        data = callback(*args)
        binaries.append(base64.b64encode(device_image(bytes(data))).decode("ascii"))
        return data
    tvm_ffi.register_global_func("tilelang_callback_hcu_compile", capture_binary, override=True)
    calls, tensors = [], []
    def trace_compile(*args, **kwargs):
        before = len(binaries)
        kernel = compile_kernel(*args, **kwargs)
        functions = list(kernel.adapter.device_mod.functions.items())
        if len(functions) != 1 or len(binaries) != before+1:
            raise ValueError("kernel must provide one device binary and launch")
        symbol, func = functions[0]
        sizes = {str(k):int(v) for k,v in func.attrs["thread_extent"].items()}
        buffers = [kernel.prim_func.buffer_map[p].name for p in kernel.prim_func.params]
        params = [buffers.index(p.name) for p in func.params]
        def launch(*values):
            indices = []
            for index in params:
                tensor = values[index]
                idx = next((i for i,t in enumerate(tensors) if t is tensor),None)
                if idx is None:
                    idx = len(tensors)
                    tensors.append(tensor)
                indices.append(idx)
            calls.append({"binary":before,"symbol":symbol.name_hint,"args":indices,
                          "grid":[sizes.get("blockIdx."+axis,1) for axis in "xyz"],
                          "block":[sizes.get("threadIdx."+axis,1) for axis in "xyz"],
                          "shared":int(func.attrs.get("dyn_shared_memory_buf",0))})
        launch.get_kernel_source = kernel.get_kernel_source
        return launch
    tilelang.compile = trace_compile
    candidate_root = Path(os.environ.get("HLK_CANDIDATE_ROOT", "/candidate")).resolve()
    source = candidate_root / request["entry"]
    module = load_candidate(source, source_root=candidate_root)
    result = {}
    for case in request["cases"]:
        binaries.clear()
        calls.clear()
        tensors[:] = [torch.empty(shape,dtype=getattr(torch,dtype),device="meta") for shape,dtype in case["io"]]
        kernel = module.build(*case["shape"], **request["plan"])
        with WorkspaceTrace():
            kernel(*tuple(tensors))
        result[case["key"]] = {"binaries":list(binaries),"calls":list(calls),
                               "workspace":[[list(t.shape),str(t.dtype).split(".")[-1]]
                                            for t in tensors[len(case["io"]):]]}
    return result


if __name__ == "__main__":
    print("HCU_DEVICE_PACKAGE="+json.dumps(export(json.loads(Path(sys.argv[1]).read_bytes())),separators=(",",":")))
