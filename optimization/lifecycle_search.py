"""Matched three-input selection using only outcomes in the observed history."""
import math
import random
import numpy as np

MODES=("none","logical","layered")


def design(items,seed):
    ordered=list(items)
    random.Random(seed).shuffle(ordered)
    strategies=list(dict.fromkeys(r["plan"]["strategy"] for r in items))
    first=[next(r for r in ordered if r["plan"]["strategy"]==s) for s in strategies]
    return first+[r for r in ordered if r not in first]


def choose(items,history,mode,seed):
    if mode not in MODES:raise ValueError("unknown analysis mode")
    lookup={r["key"]:r for r in items}
    if len(lookup)!=len(items) or any(r["key"] not in lookup for r in history):
        raise ValueError("trajectory contains an unknown or duplicate candidate")
    visited=[r["key"] for r in history]
    if len(set(visited))!=len(visited):raise ValueError("trajectory repeats a candidate")
    remaining=[r for r in design(items,seed) if r["key"] not in visited]
    if not remaining:return None
    observed=[r for r in history if r.get("wall_us") is not None]
    if any(not math.isfinite(r["wall_us"]) or r["wall_us"]<=0 for r in observed):
        raise ValueError("invalid observed latency")
    if len(history)<len({r["plan"]["strategy"] for r in items}) or len(observed)<3:
        return remaining[0]
    full=np.array([r["vectors"][mode] for r in items],dtype=float)
    center=full.mean(axis=0);scale=full.std(axis=0);scale[scale<1e-12]=1
    x=np.array([(lookup[r["key"]]["vectors"][mode]-center)/scale for r in observed])
    target=np.log([r["wall_us"] for r in observed])
    weights=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(target-target.mean()))
    return min(remaining,key=lambda r:(float(((r["vectors"][mode]-center)/scale)@weights),r["key"]))


def replay(items,observations,mode,budget,seed):
    if type(budget) is not int or budget<=0:raise ValueError("budget must be positive")
    history=[]
    for _ in range(min(budget,len(items))):
        item=choose(items,history,mode,seed)
        row=observations[item["key"]]
        history.append({**row,"key":item["key"]})
    return summarize(history,budget)


def summarize(history,budget):
    valid=[r for r in history if r.get("wall_us") is not None]
    best=min(valid,key=lambda r:r["wall_us"]) if valid else None
    curve=[];incumbent=None
    for i,row in enumerate(history,1):
        if row.get("wall_us") is not None and (incumbent is None or row["wall_us"]<incumbent["wall_us"]):
            incumbent=row
        curve.append({"attempt":i,"key":row["key"],"status":row["status"],
                      "best_key":incumbent["key"] if incumbent else None,
                      "best_us":incumbent["wall_us"] if incumbent else None})
    return {"requested_budget":budget,"actual_attempts":len(history),"failures":len(history)-len(valid),
            "best":best,"curve":curve,"history":history,
            "replayed_process_seconds":sum(r.get("process_seconds",0) for r in history)}
