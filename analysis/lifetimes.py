"""Versioned lifetime facts with explicit evidence, timeline and allocation units."""
from dataclasses import asdict, dataclass
from math import prod

DTYPES={"float16":2,"float32":4,"float64":8,"int32":4,"int64":8,"int8":1}
LEVELS={"static_model","source_lexical","compiled_graph","hardware_profile"}


@dataclass(frozen=True)
class Lifetime:
    name: str
    shape: tuple | None
    dtype: str | None
    storage: str
    unit: str
    produced: int | None
    last_use: int | None
    extent: str
    evidence_level: str
    reuse_count: int | None = None
    recomputable: bool | None = None

    def __post_init__(self):
        if self.evidence_level not in LEVELS or self.unit not in ("invocation","block","thread"):
            raise ValueError("unsupported lifetime evidence or allocation unit")
        if self.dtype is not None and self.dtype not in DTYPES:
            raise ValueError("unsupported lifetime dtype")
        if self.shape is not None and (not isinstance(self.shape,tuple) or
                any(type(v) is not int or v<=0 for v in self.shape)):
            raise ValueError("invalid logical shape")
        if (self.produced is None)!=(self.last_use is None):
            raise ValueError("both lifetime bounds must be known or unknown")
        if self.produced is not None and (type(self.produced) is not int or type(self.last_use) is not int
                or not 0<=self.produced<=self.last_use):
            raise ValueError("invalid lifetime interval")
        if self.reuse_count is not None and (type(self.reuse_count) is not int or self.reuse_count<0):
            raise ValueError("invalid reuse count")
        if self.recomputable is not None and type(self.recomputable) is not bool:
            raise ValueError("recomputability must be known boolean or null")

    @property
    def bytes(self):
        return prod(self.shape)*DTYPES[self.dtype] if self.shape is not None and self.dtype is not None else None

    def to_dict(self):
        return {**asdict(self),"shape":list(self.shape) if self.shape is not None else None,"bytes":self.bytes}


def summarize(lifetimes):
    groups={}
    for life in lifetimes:
        key=f"{life.extent}:{life.unit}:{life.storage}"
        groups.setdefault(key,[]).append(life)
    peaks={}
    for key,group in groups.items():
        if any(r.bytes is None or r.produced is None for r in group):
            peaks[key]=None
        else:
            peaks[key]=max((sum(r.bytes for r in group if r.produced<=s<=r.last_use)
                            for s in {r.produced for r in group}),default=0)
    return {"peaks":peaks,"lifetimes":[r.to_dict() for r in lifetimes],
            "meaning":"logical live payload by timeline and allocation unit; not physical registers or allocator reservation"}


def compiled_lifetimes(case):
    graph=case["graph"]
    lives=[]
    for index,(shape,dtype) in enumerate(graph["workspace"],len(case["io"])):
        uses=[j for j,call in enumerate(graph["calls"]) if index in call["args"]]
        lives.append(Lifetime(f"workspace:{index}",tuple(shape),dtype,"workspace","invocation",
                     min(uses) if uses else None,max(uses) if uses else None,"launch","compiled_graph",len(uses),None))
    return {"schema_version":1,"evidence_level":"compiled_graph","summary":summarize(lives),
            "reserved_workspace_bytes":sum(r.bytes for r in lives),"physical_dram_bytes":None,
            "launches":[{"position":i,"symbol":c["symbol"],"grid":c["grid"],"block":c["block"],
                         "total_blocks":prod(c["grid"]),"threads_per_block":prod(c["block"]),
                         "dynamic_shared_bytes_per_block":c["shared"],"arguments":c["args"]}
                        for i,c in enumerate(graph["calls"])],
            "unknown":["physical_dram_bytes","private_register_liveness","occupancy","total_static_lds_bytes"]}


def feature_vector(base,lifetimes,mode):
    if mode not in ("none","logical","layered"):
        raise ValueError("unknown lifetime feature mode")
    if mode=="none":
        return list(base)
    if any(r.evidence_level!="static_model" or r.bytes is None or r.produced is None for r in lifetimes):
        raise ValueError("ranking requires complete comparable static-model facts")
    peaks=summarize(lifetimes)["peaks"]
    workspace=peaks.get("logical_stage:invocation:workspace",0)
    shared=peaks.get("logical_stage:block:shared",0)
    fragment=peaks.get("logical_stage:block:fragment",0)
    if mode=="logical":
        return [*base,workspace/1024,(shared+fragment)/1024]
    area=sum(r.bytes*(r.last_use-r.produced+1) for r in lifetimes if r.unit=="block")
    return [*base,workspace/1024,shared/1024,fragment/1024,area/1024]
