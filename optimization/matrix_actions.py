"""Shape-local search state. Remove tested programs before the next LLM request."""
import ast
from optimization.body_edit import signature, validate
from optimization.body_probes import preflight
from analysis.body_replay import counterexample


def fingerprint(config, body):
    return signature(body,config[-1],config[:3])


def options(key, cfg, body, seen):
    """Distinct, compilable-looking changes. Do not exclude a tile for a different body."""
    m,n,b,t=cfg
    fused=key=="L04"
    legal=[(128,128),(64,128),(128,64),(64,64)] if fused else [(32,64),(64,32),(64,64),(128,64),(64,128)]
    launches=[[bm,bn,bk,nt] for bm,bn in legal for bk in (16,32,64)
              for nt in (128,256) if min(bm,bn)>=64 or nt==128]
    choices={}
    for launch in launches:
        if sum(u!=v for u,v in zip(cfg,launch))>2:
            continue
        if fused and launch[0]*launch[1]>8192 and launch[-1]==128:
            continue
        if fingerprint(launch,body) not in seen:
            choices["x".join(map(str,launch))]=(launch,body)
    # For explicit body edits the full launch remains a legal choice.
    return choices


def materialize(key,dims,config,body,seen):
    body=validate(body,True)
    kind={"L04":"tall","L01":"aligned","M04":"tail"}[key]
    preflight(kind,body,config[:3],dims)
    if key=="M04":
        error=counterexample(kind,body,config[:3],dims)
        if error:
            raise ValueError(error)
    sig=fingerprint(config,body)
    if sig in seen:
        raise ValueError("repeated launch and loop; choose a fresh axis")
    return sig,body


def strategy(body):
    tree=ast.parse(body)
    ops=[n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call)]
    return dict(loop="pipeline" if "Pipelined" in ops else "serial",
                shared=ops.count("alloc_shared"),copies=ops.count("copy"),
                interior_branch=any(isinstance(n,ast.If) for n in tree.body))
