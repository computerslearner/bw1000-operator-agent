"""Materialize finite source spaces and observe them through the isolated device backend."""
import hashlib
import json
import math
import random
import time
from pathlib import Path

from agent.source_preflight import validate_sources
from agent.source_scoring import bound, receipt, stage
from analysis.lifetimes import feature_vector
from optimization.candidate_spaces import configurations
from optimization.candidates import CandidateStore
from optimization.jobs import device_slot
from optimization.registry import resolve_task_component
from optimization.search_protocol import Proposal
from optimization.source_transforms import apply
from runner.contract import ROOT
from runner.observation import digest, observation_task
from runner.task_registry import get_task_adapter


def prepare(task, baseline, sources):
    report=json.loads(bound(baseline).read_bytes())
    actual,rows=observation_task(report,full=True)
    if actual.key!=task or report["status"]!="provisional_pass":
        raise ValueError("search needs a correct full-contract baseline")
    adapter=get_task_adapter(task);store=CandidateStore();items=[]
    shapes=list(dict.fromkeys(tuple(r[a] for a in adapter.task.dimensions) for r in rows))
    def append(candidate,plan,origin,proof):
        from analysis.lifecycle_models import get_model
        model=get_model(task);vectors=[]
        for shape in shapes:
            raw=model.analyze(candidate,shape,plan) if model else None
            if raw is not None:
                vectors.append(feature_vector(raw["base_vector"],raw["lifetimes"],"layered"))
        features=tuple(sum(x)/len(x) for x in zip(*vectors)) if vectors else (0.,)*7
        items.append(Proposal(candidate.id,candidate.manifest_sha256,plan,origin,features,proof))
    for spec in sources:
        kind=spec.get("kind")
        if kind=="registered":
            if set(spec)-{"kind","limit"}:raise ValueError("unknown registered-space field")
            source=ROOT/adapter.default_source
            parent=store.register(task,source.parent,source.name)
            space=resolve_task_component(task,"candidate_space")
            plans=configurations(task)
            limit=spec.get("limit",len(plans))
            if type(limit) is not int or limit<1:raise ValueError("invalid space limit")
            for plan in plans[:limit]:
                child=space.materialize(store,task,parent,plan)
                append(child,plan,kind,{"parent":parent.id})
        elif kind in ("snapshot","model_receipt"):
            if set(spec)-{"kind","candidate","plan","evidence"}:raise ValueError("unknown snapshot field")
            if kind=="model_receipt" and not spec.get("evidence"):raise ValueError("model source needs its receipt")
            proof=spec.get("evidence",{})
            if proof:
                origin_record=json.loads(bound(proof).read_bytes())
                if kind=="model_receipt" and origin_record.get("candidate",origin_record.get("source_candidate_id"))!=spec["candidate"]:
                    raise ValueError("model receipt belongs to another source")
            append(store.load(spec["candidate"],task_key=task,task_hash=report["task_hash"]),spec["plan"],kind,proof)
        elif kind=="transform":
            if set(spec)-{"kind","parent","action","plans","column_tiles"}:raise ValueError("unknown transform field")
            parent=store.load(spec["parent"],task_key=task,task_hash=report["task_hash"])
            action=spec["action"]
            if action=="storage_strategy":
                for plan in spec["plans"]:
                    child,proof=apply(store,task,parent,plan,action);append(child,plan,kind,proof)
            elif action=="column_mapping":
                plan={**report["plan"],"strategy":"column_map","tile":None}
                for tile in spec["column_tiles"]:
                    child,proof=apply(store,task,parent,{},action,column_tile=tile);append(child,plan,kind,proof)
            else:raise ValueError("unknown source transform")
        else:raise ValueError("unknown proposal source")
    return items


class FiniteProposer:
    def __init__(self, items, method, seed):
        if method not in ("grid","random","static","structural","calibrated"):raise ValueError("unknown search method")
        if type(seed) is not int or seed<0:raise ValueError("invalid seed")
        self.items,self.method,self.seed=items,method,seed

    def propose(self, history):
        from optimization.fusion_search import rank
        visited={r["proposal_index"] for r in history}
        remaining=[{"index":i,"plan":p.plan,"vector":list(p.features),"prior":sum(p.features)}
                   for i,p in enumerate(self.items) if i not in visited]
        if not remaining:return None
        observed=[{**r,"vector":list(self.items[r["proposal_index"]].features)} for r in history]
        row=rank(remaining,observed,self.method,random.Random(self.seed+len(history)))
        return row["index"],self.items[row["index"]]


class SourceFilter:
    def __init__(self, task, task_hash):
        self.task,self.task_hash=task,task_hash

    def check(self, proposal):
        try:
            candidate=CandidateStore().load(proposal.candidate,task_key=self.task,task_hash=self.task_hash)
            if candidate.manifest_sha256!=proposal.manifest:return "source manifest changed"
            validate_sources(candidate.files,candidate.manifest["entry"],len(get_task_adapter(self.task).task.dimensions))
        except (ValueError,TypeError,SyntaxError) as error:
            return str(error)
        return None


def process_costs(work):
    result={}
    paths=sorted(Path(work).rglob("process.json"),key=lambda p:(len(p.parts),str(p)))
    included=[]
    for p in paths:
        if any(parent.parent in p.parents for parent in included):continue
        included.append(p);value=json.loads(p.read_bytes())
        result[str(p)]={"seconds":value.get("seconds"),"model_tokens":0,
                        "sha256":digest(p),"status":value.get("status")}
    return result


class DeviceObserver:
    def __init__(self, task, baseline, *, seconds=900):
        self.task,self.baseline,self.seconds=task,baseline,seconds

    def observe(self, proposal, work):
        state={"spec":{"baseline":self.baseline,"limits":{"wall":self.seconds},"cpu_affinity":[16]},
               "started":time.time()}
        args=["--task",self.task,"--candidate-id",proposal.candidate,"--scope","all",
              "--block",str(proposal.plan["block"]),"--threads",str(proposal.plan["threads"])]
        with device_slot(wait_seconds=900) as slot:
            path,report=stage(state,work,"observe","runner.evaluate",args,[proposal.candidate],slot)
        row={"status":report["status"],"wall_geomean_us":None,"evaluation":receipt(path),
             "costs":process_costs(work)}
        from analysis.device_resources import bound_package
        if report["status"]=="provisional_pass":
            _,package_path,package=bound_package(report)
            body={k:v for k,v in package.items() if k!="manifest"}
            row["device_signature"]=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            row["package"]=receipt(package_path)
            values={r["shape_id"]:r["candidate"]["wall_group_mean_us"]["median_us"] for r in report["timing"]["shapes"]}
            if not values or any(not math.isfinite(v) or v<=0 for v in values.values()):raise ValueError("invalid timing")
            row.update(shape_wall_us=values,wall_geomean_us=math.exp(sum(map(math.log,values.values()))/len(values)))
        row["cache_hits"]=int(not any("/compile-" in p for p in row["costs"]))
        return row
