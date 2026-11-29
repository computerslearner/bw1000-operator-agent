"""Dispatch validated exported packages with a contract reference fallback."""
import json
import math
from pathlib import Path

from agent.source_scoring import bound, receipt
from runner.process import save
from runner.task_registry import get_task_adapter


def reference_catalog(task, target):
    adapter=get_task_adapter(task)
    value={"schema_version":1,"task":task,"task_hash":adapter.contract_descriptor()["task_hash"],
           "policy":"fixed","fixed_key":None,"entries":[],"device_pci_bus_id":None,
           "formal_performance_eligible":False}
    save(Path(target),value);return value


def freeze(search_path, target, *, policy="nearest", fixed_key=None, extra_evaluations=()):
    from analysis.device_resources import bound_package
    if policy not in ("fixed","nearest","weighted3"):raise ValueError("unknown dispatch policy")
    search=json.loads(Path(search_path).read_bytes());adapter=get_task_adapter(search["task"]);entries=[];seen=set();pci=set()
    if search["status"] not in ("completed","development_complete"):raise ValueError("search is incomplete")
    attempts=list(search["attempts"])
    for ref in extra_evaluations:
        from runner.observation import observation_task
        report=json.loads(bound(ref).read_bytes())
        task,_=observation_task(report,full=True)
        if task.key!=adapter.key or report["status"]!="provisional_pass":raise ValueError("agent runtime candidate is not correct for this task")
        values=[r["candidate"]["wall_group_mean_us"]["median_us"] for r in report["timing"]["shapes"]]
        if not values or any(not math.isfinite(v) or v<=0 for v in values):raise ValueError("invalid agent candidate timing")
        attempts.append({"status":"provisional_pass","candidate_id":report["source_candidate_id"],
                         "plan":report["plan"],"evaluation":ref,"key":"agent-"+report["candidate_id"],
                         "wall_geomean_us":math.exp(sum(map(math.log,values))/len(values))})
    for row in attempts:
        if row["status"]!="provisional_pass" or not row.get("wall_geomean_us"):continue
        evaluation=row.get("evaluation") or {"path":row["report"],"sha256":row["report_sha256"]}
        report=json.loads(bound(evaluation).read_bytes())
        candidate,path,package=bound_package(report)
        if report["task_hash"]!=adapter.contract_descriptor()["task_hash"] or report["source_candidate_id"]!=row["candidate_id"]:
            raise ValueError("dispatch candidate contract mismatch")
        signature=(candidate.id,json.dumps(report["plan"],sort_keys=True))
        if signature in seen:continue
        seen.add(signature);pci.add(report["device"]["pci_bus_id"])
        measurements=[{"shape":[r[a] for a in adapter.task.dimensions],"wall_us":r["candidate"]["wall_group_mean_us"]["median_us"]}
                      for r in report["timing"]["shapes"]]
        entries.append({"key":row.get("key") or str(len(entries)),"candidate":candidate.id,"plan":row["plan"],
                        "evaluation":evaluation,"package":receipt(path),"measurements":measurements,
                        "wall_geomean_us":row["wall_geomean_us"]})
    if not entries or len(pci)!=1:raise ValueError("runtime catalog needs correct candidates on one physical device")
    fixed_key=fixed_key or min(entries,key=lambda r:r["wall_geomean_us"])["key"]
    if fixed_key not in {r["key"] for r in entries}:raise ValueError("unknown fixed implementation")
    value={"schema_version":1,"task":adapter.key,"task_hash":adapter.contract_descriptor()["task_hash"],
           "search":receipt(Path(search_path)),"agent_evaluations":list(extra_evaluations),"policy":policy,"fixed_key":fixed_key,"entries":entries,
           "device_pci_bus_id":next(iter(pci)),"formal_performance_eligible":False}
    save(Path(target),value);return value


def distance(a,b):
    return sum(abs(math.log(x)-math.log(y)) for x,y in zip(a,b))


class DeviceBackend:
    def supports(self, inputs, pci):
        if not all(x.is_cuda and x.is_contiguous() for x in inputs):return False
        from runner.device import verify_assigned_device
        return verify_assigned_device()["pci_bus_id"]==pci

    def load(self, case):
        from runner.device_package import LaunchGraph
        return LaunchGraph(case["graph"],case["io"])


class BoundOperator:
    def __init__(self, catalog, *, backend=None):
        self.catalog=json.loads(Path(catalog).read_bytes())
        if self.catalog.get("schema_version")!=1:raise ValueError("unknown runtime catalog version")
        self.adapter=get_task_adapter(self.catalog["task"]);self.task=self.adapter.task
        if self.task is None or self.adapter.contract_descriptor()["task_hash"]!=self.catalog["task_hash"]:
            raise ValueError("runtime task contract changed")
        if self.catalog["policy"] not in ("fixed","nearest","weighted3"):raise ValueError("unknown runtime policy")
        self.reference=self.task.reference.reference
        self.backend=backend or DeviceBackend();self.packages={};self.kernels={}
        self.stats={"device_calls":0,"reference_calls":0,"cold_loads":0,"fallback_reasons":{}}
        for entry in self.catalog["entries"]:
            report=json.loads(bound(entry["evaluation"]).read_bytes());package=json.loads(bound(entry["package"]).read_bytes())
            if report["status"]!="provisional_pass" or report["task_hash"]!=self.catalog["task_hash"] or report["source_candidate_id"]!=entry["candidate"]:
                raise ValueError("unverified runtime implementation")
            if package["manifest"]!=report["source_manifest_sha256"] or package["plan"]!=report["plan"]:
                raise ValueError("runtime package binding changed")
            if report["device_packages"][entry["candidate"]]!=entry["package"]["sha256"]:
                validation=json.loads(bound(entry["specialization_validation"]).read_bytes()) if entry.get("specialization_validation") else None
                if (validation is None or validation.get("status")!="provisional_pass" or validation.get("package")!=entry["package"]
                        or validation.get("source_evaluation")!=entry["evaluation"] or validation.get("candidate")!=entry["candidate"]
                        or validation.get("task_hash")!=self.catalog["task_hash"]
                        or validation.get("device",{}).get("pci_bus_id")!=self.catalog["device_pci_bus_id"]
                        or set(validation.get("validated_shapes",[]))!=set(package["cases"])
                        or not validation.get("checks") or any(r["status"]!="provisional_pass" for r in validation["checks"])):
                    raise ValueError("runtime package differs from its validated specialization")
            self.packages[entry["key"]]=package

    def choose(self, shape):
        case_key="x".join(map(str,shape))
        entries=[r for r in self.catalog["entries"] if case_key in self.packages[r["key"]]["cases"]]
        if self.catalog["policy"]=="fixed":
            return next((r for r in entries if r["key"]==self.catalog["fixed_key"]),None)
        def score(entry):
            nearest=sorted(entry["measurements"],key=lambda r:distance(shape,r["shape"]))
            if self.catalog["policy"]=="nearest":return nearest[0]["wall_us"]
            rows=nearest[:3];weights=[1/max(1e-6,distance(shape,r["shape"])) for r in rows]
            return math.exp(sum(w*math.log(r["wall_us"]) for w,r in zip(weights,rows))/sum(weights))
        return min(entries,key=lambda r:(score(r),r["key"])) if entries else None

    def __call__(self, *inputs, shape, use_reference=False):
        import torch
        shape=tuple(shape)
        if len(shape)!=len(self.task.dimensions) or any(type(n) is not int or n<=0 for n in shape):
            raise ValueError("runtime shape differs from task dimensions")
        if len(inputs)!=len(self.task.input_names) or any(str(x.dtype).removeprefix("torch.")!=self.task.input_dtype for x in inputs):
            raise ValueError("runtime input count or dtype differs from contract")
        if any(x.device!=inputs[0].device for x in inputs):raise ValueError("runtime inputs span devices")
        entry=None if use_reference else self.choose(shape)
        reason="requested_reference" if use_reference else "uncompiled_shape" if entry is None else None
        if entry is not None and not self.backend.supports(inputs,self.catalog["device_pci_bus_id"]):reason="unsupported_device_or_layout"
        if reason:
            self.stats["reference_calls"]+=1
            self.stats["fallback_reasons"][reason]=self.stats["fallback_reasons"].get(reason,0)+1
            return self.reference(*inputs)
        case_key="x".join(map(str,shape));case=self.packages[entry["key"]]["cases"][case_key]
        if any(list(value.shape)!=dims or str(value.dtype).removeprefix("torch.")!=dtype for value,(dims,dtype) in zip(inputs,case["io"][:-1])):
            raise ValueError("runtime tensor geometry differs from shape specialization")
        key=(entry["key"],case_key)
        if key not in self.kernels:
            self.kernels[key]=self.backend.load(case);self.stats["cold_loads"]+=1
        dims,dtype=case["io"][-1]
        output=torch.empty(dims,dtype=getattr(torch,dtype),device=inputs[0].device)
        self.kernels[key](*inputs,output);self.stats["device_calls"]+=1
        return output
