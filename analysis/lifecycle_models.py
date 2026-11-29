"""Task-registered logical models, applicable only to matching source structure."""
import ast
import importlib
import math
from pathlib import Path

from analysis.fusion_liveness import features as legacy_features
from analysis.lifetimes import Lifetime,summarize
from optimization.source_transforms import specialize,template_signature
from runner.contract import ROOT
from runner.observation import digest
from runner.task_registry import get_task_adapter,read_catalog


class FusionModel:
    def __init__(self,strategies,kind):
        self.strategies=tuple(strategies)
        self.kind=kind

    def matches(self,candidate,plan):
        if plan["strategy"] not in self.strategies or len(candidate.files)!=1:return False
        template=(ROOT/get_task_adapter(candidate.manifest["task_key"]).default_source).read_text()
        source=candidate.files[candidate.manifest["entry"]].decode()
        if template_signature(source)==template_signature(template):
            tree=ast.parse(source)
            constants={n.targets[0].id:n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
                       and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
            if constants.get("STRATEGY")!=plan["strategy"]:return False
            if plan["tile"] and [constants.get("tile_"+a) for a in "mnk"]!=plan["tile"]:return False
            return True
        expected=specialize(template,plan)
        return ast.dump(ast.parse(source),include_attributes=False)==ast.dump(ast.parse(expected),include_attributes=False)

    def analyze(self,candidate,shape,plan):
        if not self.matches(candidate,plan):return None
        m,n=shape[:2];strategy=plan["strategy"]
        lives=[]
        def add(name,dims,dtype,storage,first,last,unit="block",recomputable=None,reuse=None):
            lives.append(Lifetime(name,tuple(dims),dtype,storage,unit,first,last,"logical_stage","static_model",reuse,recomputable))
        if self.kind=="residual":
            width=max(plan["threads"],1<<(n-1).bit_length())
            if strategy=="writeback":
                add("residual_U",(m,n),"float16","workspace",0,2,"invocation",True,2)
                add("values",(width,),"float32","fragment",1,3)
                add("squared",(width,),"float32","fragment",1,2)
                add("total",(1,),"float32","fragment",2,3)
            else:
                if strategy=="retain":add("retained_U",(width,),"float16","fragment",0,2,recomputable=True,reuse=2)
                add("squared",(width,),"float32","fragment",0,1)
                add("total",(1,),"float32","fragment",1,2)
        else:
            tm,tn,tk=plan["tile"]
            add("left",(tm,tk),"float16","shared",0,1,recomputable=True)
            add("right",(tk,tn),"float16","shared",0,1,recomputable=True)
            add("accumulator",(tm,tn),"float32","fragment",0,2,recomputable=True)
            count={"full":0,"partial":1,"separate":2}[strategy]
            for i in range(count):add(f"epilogue-{i}",(m,n),"float16","workspace",i,i+1,"invocation",True)
        legacy=legacy_features(candidate.manifest["task_key"],shape,strategy,tile=plan["tile"],threads=plan["threads"])
        return {"schema_version":1,"evidence_level":"static_model","model":self.kind+"-logical-v1",
                "candidate":candidate.id,"source_manifest_sha256":candidate.manifest_sha256,
                "source_files":candidate.manifest["files"],"shape":list(shape),"plan":plan,
                "base_vector":[legacy["read_write_bytes"]/1e6,legacy["kernel_launches"],math.log1p(legacy["padded_elements"])],
                "read_write_bytes":legacy["read_write_bytes"],"kernel_launches":legacy["kernel_launches"],
                "tail_work_items":legacy["padded_elements"],"summary":summarize(lives),
                "lifetimes":lives,"model_source_sha256":digest(Path(__file__)),
                "unknown":["physical_dram_bytes","private_register_liveness","occupancy","compiler_reduction_scratch"],
                "read_write_meaning":"logical accesses assuming the documented model; caches and transactions are not observed"}


residual=FusionModel(("retain","recompute","writeback"),"residual")
matmul=FusionModel(("full","partial","separate"),"matmul")


def get_model(task):
    binding=read_catalog().get(task,{}).get("lifecycle")
    if binding is None:return None
    if set(binding)!={"version","model"} or binding["version"]!=1:
        raise ValueError("unsupported lifecycle binding")
    module,name=binding["model"].split(":")
    model=getattr(importlib.import_module(module),name)
    if not callable(getattr(model,"analyze",None)):raise TypeError("lifecycle model must implement analyze")
    return model
