"""Trusted launch of device-only code objects in the scoring container."""
import base64
import ctypes as C
import json
import math
import re
from pathlib import Path

PACKAGES = Path("/opt/hlk-device-packages")

def bounded(x, low, high):
    return type(x) is int and low <= x <= high

def checked_graph(graph, inputs):
    if not isinstance(graph,dict) or set(graph) != {"calls","binaries","workspace"}:
        raise ValueError("invalid device package fields")
    calls, objects, workspace = (graph[k] for k in ("calls","binaries","workspace"))
    if not all(isinstance(v,list) for v in (calls,objects,workspace)) or not (1 <= len(calls) <= 16 and
            1 <= len(objects) <= 16 and len(workspace) <= 8):
        raise ValueError("device graph exceeds limits")
    scratch = 0
    for dims, dtype in workspace:
        if dtype not in ("float16","float32") or not 1 <= len(dims) <= 4 or not all(bounded(d,1,2**26) for d in dims):
            raise ValueError("invalid device temporary")
        scratch += math.prod(dims)*(2 if dtype == "float16" else 4)
    if scratch > 128*1024**2:
        raise ValueError("device temporary allocation exceeds limit")
    binaries = []
    for encoded in objects:
        raw = base64.b64decode(encoded,validate=True)
        if (not 64 <= len(raw) <= 4*1024**2 or raw[:6] != b"\x7fELF\x02\x01"
                or int.from_bytes(raw[18:20],"little") != 224):
            raise ValueError("expected a little-endian 64-bit AMDGPU code object")
        binaries.append(raw)
    for call in calls:
        if (set(call) != {"binary","symbol","args","grid","block","shared"} or
                not bounded(call["binary"],0,len(objects)-1) or not re.fullmatch(r"[A-Za-z_]\w{0,127}",call["symbol"],re.ASCII)
                or not isinstance(call["args"],list) or not 1 <= len(call["args"]) <= 32
                or not all(bounded(i,0,inputs+len(workspace)-1) for i in call["args"])
                or not bounded(call["shared"],0,65536)):
            raise ValueError("invalid device entry point")
        for key, limit in (("block",1024),("grid",2**28)):
            dims = call[key]
            if len(dims) != 3 or not all(bounded(d,1,limit) for d in dims) or math.prod(dims)>limit:
                raise ValueError("invalid launch dimensions")
    return binaries

class LaunchGraph:
    def __init__(self, graph, io):
        import torch
        self.io = io
        self.workspace = graph["workspace"]
        self.modules = []
        self.steps = []
        self.lib = C.CDLL("/opt/dtk/hip/lib/libamdhip64.so")
        self.lib.hipModuleLoadData.argtypes = [C.POINTER(C.c_void_p),C.c_void_p]
        self.lib.hipModuleGetFunction.argtypes = [C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.lib.hipModuleLaunchKernel.argtypes = [C.c_void_p,*([C.c_uint]*7),C.c_void_p,C.c_void_p,C.c_void_p]
        torch.cuda.init()
        for binary in checked_graph(graph,len(io)):
            module = C.c_void_p()
            self.check(self.lib.hipModuleLoadData(C.byref(module),binary))
            self.modules.append(module)
        for step in graph["calls"]:
            func = C.c_void_p()
            self.check(self.lib.hipModuleGetFunction(C.byref(func),self.modules[step["binary"]],step["symbol"].encode()))
            self.steps.append((func,[*step["grid"],*step["block"],step["shared"]],step["args"]))

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"HIP device module error {status}")

    def __call__(self,*args):
        import torch
        if len(args) != len(self.io):
            raise ValueError("device argument count mismatch")
        tensors = list(args)
        for dims,dtype in self.workspace:
            tensors.append(torch.empty(dims,dtype=getattr(torch,dtype),device=args[0].device))
        stream = torch.cuda.current_stream().cuda_stream
        for func,launch,indices in self.steps:
            packed = (C.c_void_p * len(indices))(*(tensors[i].data_ptr() for i in indices))
            size = C.c_size_t(C.sizeof(packed))
            extra = (C.c_void_p * 5)(1,C.addressof(packed),2,C.addressof(size),3)
            self.check(self.lib.hipModuleLaunchKernel(func,*launch,stream,None,extra))

def prepared_launch_binding():
    """Identify the installed optional host extension before selecting a scoring backend."""
    from importlib.util import find_spec
    from runner.observation import digest
    spec = find_spec("runner._hip_launch")
    if spec is None:
        raise RuntimeError("build the HIP launcher with python scripts/build_hip_launch.py")
    return {"backend": "hip-prepared-single-v1", "binary_sha256": digest(Path(spec.origin)),
            "loader_sha256": digest(Path(__file__))}


def prepare_launch(graph):
    """Keep the generic executor for workspace and multi-launch graphs."""
    if graph.workspace or len(graph.steps) != 1:
        return graph
    from runner import _hip_launch
    func, dims, indices = graph.steps[0]
    return _hip_launch.prepare(graph, func.value, dims, indices, len(graph.io))


def load_graphs(source_root, shapes, plan, *, progress=None):
    import time
    from runner.observation import digest
    if source_root is None:
        raise ValueError("device scoring requires a source manifest")
    manifest = Path(source_root).parent/"manifest.json"
    cid = json.loads(manifest.read_bytes())["candidate_id"]
    if not re.fullmatch("[a-f0-9]{64}",cid):
        raise ValueError("invalid candidate identity")
    package = json.loads((PACKAGES / (cid+".json")).read_bytes())
    if package["manifest"] != digest(manifest) or package["plan"] != plan:
        raise ValueError("device package/source or plan mismatch")
    import os
    expected = os.environ.get("HLK_PREPARED_LAUNCH_BINDING")
    use_prepared = expected is not None
    strict = os.environ.get("HLK_FORBID_CTYPE_FALLBACK") == "1"
    if strict and not use_prepared:
        raise RuntimeError("strict device scoring requires a prepared launcher binding")
    if use_prepared and json.loads(expected) != prepared_launch_binding():
        raise ValueError("prepared host launcher differs from the selected scoring backend")
    kernels, records = {}, []
    for shape in sorted(set(shapes)):
        if progress:
            progress("device_package_load_start", shape)
        key = "x".join(map(str,shape if isinstance(shape,tuple) else (shape,)))
        start = time.perf_counter()
        row = package["cases"][key]
        graph = LaunchGraph(row["graph"],row["io"])
        kernels[shape] = prepare_launch(graph) if use_prepared else graph
        if strict and kernels[shape] is graph:
            raise RuntimeError("device graph requires ctypes but fallback is forbidden")
        records.append({"shape":shape,"status":"passed","seconds":time.perf_counter()-start,
                        "launch_backend":"prepared" if kernels[shape] is not graph else "ctypes",
                        "device_package_sha256":digest(PACKAGES/(cid+".json"))})
        if progress:
            progress("device_package_load_end", shape, seconds=records[-1]["seconds"])
    return kernels,records
