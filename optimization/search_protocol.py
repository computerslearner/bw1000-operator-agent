"""Versioned contracts for proposal, filtering, observation, update, stopping and selection."""
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Protocol

from optimization.plans import CandidatePlan


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


@dataclass(frozen=True)
class Proposal:
    candidate: str
    manifest: str
    plan: dict
    origin: str
    features: tuple = (0.,0.,0.,0.,0.,0.,0.)
    evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        if any(not isinstance(v,str) or not re.fullmatch("[a-f0-9]{64}",v) for v in (self.candidate,self.manifest)):
            raise ValueError("proposal needs source and manifest digests")
        CandidatePlan.from_dict(self.plan)
        if not self.origin or not self.features or any(not math.isfinite(v) for v in self.features):
            raise ValueError("invalid proposal origin or features")

    @property
    def key(self):
        return hashlib.sha256(canonical([self.candidate,self.manifest,self.plan]).encode()).hexdigest()

    def to_dict(self):
        return {"candidate":self.candidate,"manifest":self.manifest,"plan":self.plan,"origin":self.origin,
                "features":list(self.features),"evidence":self.evidence,"key":self.key}


class Proposer(Protocol):
    def propose(self, history: list) -> tuple[int, Proposal] | None: ...


class CandidateFilter(Protocol):
    def check(self, proposal: Proposal) -> str | None: ...


class Observer(Protocol):
    def observe(self, proposal: Proposal, work) -> dict: ...


class Updater(Protocol):
    def update(self, history: list, observation: dict) -> list: ...


class StopRule(Protocol):
    def stop(self, history: list, remaining: int) -> bool: ...


class Selector(Protocol):
    def select(self, history: list) -> dict | None: ...


class Ledger:
    def __init__(self, records=None):
        self.records=dict(records or {})

    def record(self, identity, cost):
        if identity in self.records and self.records[identity]!=cost:
            raise ValueError("cost receipt changed")
        for name in ("seconds","model_tokens"):
            value=cost.get(name)
            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0):
                raise ValueError("invalid cost")
        self.records[identity]=dict(cost)

    def summary(self):
        return {"receipts":len(self.records),
                "model_calls":sum(r.get("model_calls",0) for r in self.records.values()),
                "process_seconds":sum(r.get("seconds") or 0 for r in self.records.values()),
                "known_model_tokens":sum(r.get("model_tokens") or 0 for r in self.records.values()),
                "unknown_process_durations":sum(r.get("seconds") is None for r in self.records.values()),
                "unknown_model_usage":sum(r.get("model_tokens") is None for r in self.records.values())}


class HistoryUpdater:
    def update(self, history, observation):
        result=dict(observation)
        latency=result.get("wall_geomean_us")
        if latency is not None and (not math.isfinite(latency) or latency<=0):
            raise ValueError("invalid observed latency")
        if result["status"]!="provisional_pass":
            result["wall_geomean_us"]=None
        return [*history,result]


class BudgetStop:
    def __init__(self, budget, *, patience=None):
        if type(budget) is not int or budget<1 or (patience is not None and (type(patience) is not int or patience<1)):
            raise ValueError("invalid search budget or patience")
        self.budget,self.patience=budget,patience

    def stop(self, history, remaining):
        if len(history)>=self.budget or remaining==0:return True
        if self.patience and len(history)>=self.patience:
            valid=[(i,r["wall_geomean_us"]) for i,r in enumerate(history)
                   if r["status"]=="provisional_pass" and r.get("wall_geomean_us")]
            if valid and len(history)-1-min(valid,key=lambda p:p[1])[0]>=self.patience:return True
        return False


class BestSelector:
    def select(self, history):
        valid=[r for r in history if r["status"]=="provisional_pass" and r.get("wall_geomean_us")]
        return min(valid,key=lambda r:r["wall_geomean_us"]) if valid else None
