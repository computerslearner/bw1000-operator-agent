"""Single-launch source and configuration policy for the six BW1000 development targets."""
import ast
import math
from dataclasses import dataclass

from analysis.body_replay import counterexample, layer_probe
from optimization.body_edit import signature, validate
from optimization.body_probes import preflight
from optimization.inherited_program import Mapping, TILES
from optimization.matrix_branch import launch, resolve, specialize
from optimization.matrix_exploration import normalize_zero, structural
from optimization.matrix_proposal import check_intent

TARGETS = {
    "tail": ("matmul_v1", "M04"),
    "fused-tail": ("matmul_bias_silu_v1", "M04"),
    "wide": ("matmul_bias_silu_v1", "L03"),
    "tall": ("matmul_bias_silu_v1", "L04"),
    "layer": ("layernorm_compat_v1", "L04"),
    "aligned": ("matmul_v1", "L01"),
}
DEVELOPMENT = ("tail", "fused-tail", "wide", "tall", "layer")
FUSED = {"fused-tail", "wide", "tall"}
TAIL = {"tail", "fused-tail"}


@dataclass(frozen=True)
class Program:
    body: str
    cfg: tuple
    group: int = 1

    @property
    def identity(self):
        digest = signature(self.body, self.cfg[-1], self.cfg[:-1] or None)
        return f"{digest}:{self.group}"


def rename(code, mapping):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in mapping:
            node.id = mapping[node.id]
    return ast.unparse(tree)


def resident(source, dims):
    """Only recognize the registered whole-row dispatcher. Keep the generic fallback intact."""
    functions = {n.name:n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}
    entry, helper = functions["build"], functions["_resident"]
    cfg = entry.body[0].value
    if (not isinstance(cfg, ast.Call) or not isinstance(cfg.func, ast.Attribute)
            or cfg.func.attr != "get" or ast.unparse(cfg.args[0]) != "dims"
            or "_resident(*dims, cfg[1])" not in ast.unparse(entry.body[-1])):
        raise ValueError("unrecognized layer dispatch")
    nt = ast.literal_eval(cfg.func.value)[tuple(dims)][1]
    if nt not in (64,128,256,512) or dims[1] % nt:
        raise ValueError("requires unpadded rows")
    kernel, = [n for n in ast.walk(helper) if isinstance(n, ast.With)]
    if ast.unparse(kernel.items[0].context_expr) != "T.Kernel(M, threads=threads)":
        raise ValueError("wrong row mapping")
    body = ast.unparse(ast.Module(body=kernel.body,type_ignores=[]))
    body = rename(body, {"G":"Gamma", "B":"Beta", "width":"N"})
    return Program(validate(body,False),(nt,)), helper, kernel, entry


def initial(key, source, dims):
    if key=="layer":
        return resident(source,dims)[0]
    info = resolve(source,dims)
    if ("Bias:" in info["code"]) != (key in FUSED):
        raise ValueError("wrong fusion contract")
    return Program(validate(info["body"],True),tuple(launch(info)))


def group_mapping(dims, cfg, group):
    """Permute rectangular grids in consecutive groups of rows without holes."""
    m,n,_ = dims
    bm,bn,_,_ = cfg
    nx,ny = math.ceil(n/bn),math.ceil(m/bm)
    if group not in (1,2,4,8) or ny % group:
        raise ValueError("group does not partition grid")
    result = [(p//group % nx, p//(group*nx)*group+p%group) for p in range(nx*ny)]
    if set(result) != {(x,y) for x in range(nx) for y in range(ny)}:
        raise ValueError("overlap or missing block")
    return result


def render(key, source, dims, program):
    """Apply to the immutable release. The program carries the full inherited target body."""
    dims = tuple(dims)
    if key=="layer":
        _,helper,kernel,entry = resident(source,dims)
        nt, = program.cfg
        if nt not in (64,128,256,512) or dims[1]%nt or program.group!=1:
            raise ValueError("unsupported row launch")
        body = validate(program.body,False)
        if any(isinstance(n,ast.Name) and n.id in ("G","B","width","threads")
               for n in ast.walk(ast.parse(body))):
            raise ValueError("reserved layer binding")
        kernel.body = ast.parse(rename(body,{"Gamma":"G","Beta":"B"})).body
        helper.name = "_explore_"+program.identity[:12]
        lines = source.splitlines(True)
        lines.insert(entry.body[0].lineno-1, f"    if dims == {dims!r}:\n"
                     f'        return tilelang.compile({helper.name}(*dims, {nt}), target={{"kind":"hcu","mcpu":"gfx936"}})\n')
        lines.insert(entry.lineno-1,ast.unparse(helper)+"\n\n")
        result = "".join(lines)
    else:
        result = specialize(source,{dims:(list(program.cfg),program.body)})
        if program.group>1:
            group = program.group
            group_mapping(dims,program.cfg,group)
            info = resolve(result,dims)
            code = info["code"]
            if code.count("as (bx, by):")!=1:
                raise ValueError("unrecognized kernel")
            nx = math.ceil(dims[1]/program.cfg[1])
            grouped = code.replace("as (bx, by):",f"as (_gx, _gy):\n"
                f"            _linear = _gy * {nx} + _gx\n"
                f"            bx = (_linear // {group}) % {nx}\n"
                f"            by = (_linear // {nx*group}) * {group} + _linear % {group}")
            result = result.replace(code,grouped,1)
    ast.parse(result)
    return result


def configurations(key,dims,parent,axis):
    cfg = parent.cfg
    if axis in ("SOURCE","MAIN","GROUP"):
        return [cfg]
    if axis=="THREADS":
        pool = [cfg[:-1]+(nt,) for nt in (64,128,256,512)]
    elif axis=="BK" and key!="layer":
        pool = [(*cfg[:2],bk,cfg[-1]) for bk in (16,32,64)]
    elif axis=="TILE" and key!="layer":
        pool = [(*tile,*cfg[2:]) for tile in TILES]
    else:
        raise ValueError("unsupported tuning axis")
    if key=="layer":
        return sorted((c for c in pool if c!=cfg and dims[1]%c[0]==0),
                      key=lambda c:(abs(dims[1]//c[0]-32),c))
    def rank(c):
        info = Mapping(*c,"peel" if key in TAIL else "direct").resources(dims,key in FUSED)
        blocks = info["blocks"]
        return (max(0,80-blocks),info["padding"],abs(c[2]-cfg[2]),abs(c[-1]-cfg[-1]),c)
    legal = []
    for c in pool:
        if c==cfg or not Mapping(*c,"peel" if key in TAIL else "direct").allowed(dims,key in FUSED):
            continue
        if key not in TAIL and any(v%b for v,b in zip(dims,c)):
            continue
        if math.ceil(dims[0]/c[0]) % parent.group:
            continue
        legal.append(c)
    return sorted(legal,key=rank)


def regions(body):
    tree = ast.parse(body)
    if (len(tree.body)==1 and isinstance(tree.body[0],ast.If) and tree.body[0].orelse
            and ast.unparse(tree.body[0].test)=="by < m // bm and bx < n // bn"):
        return tree.body[0]
    return None


def region_body(branch):
    return ast.unparse(ast.Module(body=branch.body,type_ignores=[]))


def coverage(body):
    """Reject omitted/duplicated K products on either single-launch path."""
    node = regions(body)
    paths = (node.body,node.orelse) if node else (ast.parse(body).body,)
    for path in paths:
        tree = ast.Module(body=path,type_ignores=[])
        gemms = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and n.func.attr=="gemm"]
        loops = [s for s in path if isinstance(s,ast.For) and s.iter.func.attr in ("serial","Pipelined")]
        if (len(loops)!=1 or len(gemms)!=1 or len(loops[0].iter.args)!=1
                or ast.unparse(loops[0].iter.args[0])!="steps"
                or not any(isinstance(s,ast.Expr) and s.value is gemms[0] for s in loops[0].body)):
            raise ValueError("each region requires one complete steps loop and T.gemm(a,b,acc) per K tile")


def plan_edit(key,dims,parent,proposal,seen,*,main_only=False):
    axis = proposal["launch"]
    raw = proposal["body"]
    matrix = key!="layer"
    if not isinstance(raw,str) or len(raw)>6000:
        raise ValueError("expected a short editable body")
    if main_only and axis!="MAIN":
        raise ValueError("repair only the interior")
    if axis in ("MAIN","SOURCE") and not raw.strip():
        raise ValueError("missing source")
    body = parent.body
    if raw.strip():
        body = validate(normalize_zero(raw),matrix)
        if axis=="MAIN":
            branch = regions(parent.body)
            if key not in TAIL or branch is None:
                raise ValueError("no separately editable interior")
            if main_only:
                calls = [n for n in ast.walk(ast.parse(body)) if isinstance(n,ast.Call)
                         and n.func.attr=="copy" and isinstance(n.args[0],ast.Subscript)]
                if ({ast.unparse(n.args[0].value) for n in calls} != {"A","B"}
                        or any(not isinstance(n.args[0].slice,ast.Tuple) or
                               len(n.args[0].slice.elts)!=2 or
                               not all(isinstance(x,ast.Slice) and x.step is None
                                       for x in n.args[0].slice.elts) for n in calls)):
                    raise ValueError("repair requires actual A and B slice copies in the interior")
            branch.body = ast.parse(body).body
            body = validate(ast.unparse(branch),True)
    changed = signature(body,parent.cfg[-1],parent.cfg[:-1] or None)!=parent.identity.split(":")[0]
    check_intent(proposal["hypothesis"],parent.body,body)
    if axis in ("SOURCE","MAIN") and not changed:
        raise ValueError("equivalent source")
    if matrix:
        coverage(body)
    else:
        for pattern in ("near_constant","cancellation"):
            try:
                probe = layer_probe(body,pattern)
            except (ValueError,KeyError,IndexError,TypeError,AttributeError,ArithmeticError):
                # Unsupported programs still require the isolated device gate.
                break
            if not probe["exact"]:
                raise ValueError(f"{pattern}: expected {probe['expected']}, observed {probe['observed']}")
    groups = [parent.group]
    if axis=="GROUP":
        if key not in ("wide","tall","aligned") or changed:
            raise ValueError("GROUP is a scheduling template only")
        groups = [g for g in (2,4,8) if g!=parent.group and dims[0]//parent.cfg[0]%g==0]
    reason = "repeated or no legal configuration"
    for cfg in configurations(key,dims,parent,axis):
        for group in groups:
            candidate = Program(body,cfg,group)
            if candidate.identity in seen:
                continue
            tile = cfg[:3] if matrix else None
            try:
                preflight(key,body,tile,dims)
                issue = counterexample(key,body,tile,dims)
                if issue:
                    raise ValueError(issue)
            except ValueError as exc:
                reason = str(exc)
                continue
            code_change = changed and (structural(parent.body,body,cfg) if matrix else
                layer_mechanism(parent.body)!=layer_mechanism(body))
            origin = ("mixed" if changed and cfg!=parent.cfg else "model_source" if changed
                      else "model_template" if axis=="GROUP" else "controller_parameters")
            return candidate,dict(structural=bool(code_change),origin=origin,axis=axis,
                                  config=list(cfg),group=group,signature=candidate.identity)
    raise ValueError(reason)


def layer_mechanism(body):
    tree = ast.parse(body)
    return {name:sum(isinstance(n,ast.Name) and n.id==name for n in ast.walk(tree))
            for name in ("X","Gamma","Beta")} | {
        op:sum(isinstance(n,ast.Call) and n.func.attr==op for n in ast.walk(tree))
        for op in ("reduce_sum","alloc_fragment","alloc_shared","copy")}


def actions(key,dims,parent,seen):
    """Return only untested, legal controller choices, independent of measured speed."""
    axes = ["THREADS"] if key=="layer" else ["TILE","BK","THREADS","GROUP"]
    choices = {}
    for axis in axes:
        try:
            candidate,_ = plan_edit(key,dims,parent,dict(launch=axis,body="",hypothesis="probe mapping"),seen)
        except ValueError:
            continue
        choices[axis] = dict(config=list(candidate.cfg),group=candidate.group)
    if key in TAIL and regions(parent.body):
        choices["MAIN"] = "replace only the complete interior K loop"
    return choices


def check_launch(key,dims,program,graph):
    if len(graph["calls"])!=1 or graph["workspace"]!=[]:
        raise ValueError("unexpected extra launch or workspace")
    call = graph["calls"][0]
    if key=="layer":
        grid = [dims[0],1,1]
    else:
        bm,bn,_,_ = program.cfg
        grid = [math.ceil(dims[1]/bn),math.ceil(dims[0]/bm),1]
    if (call["grid"]!=grid or call["block"]!=[program.cfg[-1],1,1]
            or not 0<=call["shared"]<=65536):
        raise ValueError("actual launch differs from planned geometry")
    return dict(grid=grid,block=call["block"],lds=call["shared"])


def target_scope(key,parent,repair):
    if (key in TAIL and repair and "T.copy" in repair and regions(parent.body)
            and "T.copy" not in region_body(regions(parent.body))):
        return "interior"
    return "body"


def view(key,dims,parent,history,arm,seen,repair=None):
    """The blind payload is constructed from an allowlist. No candidate rank or latency."""
    blind = arm=="blind"
    focus = target_scope(key,parent,None if blind else repair)
    editable = region_body(regions(parent.body)) if focus=="interior" else parent.body
    choices = {} if focus=="interior" or not history else actions(key,dims,parent,seen)
    attempts = []
    for item in history:
        proposal = item.get("proposal",{})
        attempt = dict(action=proposal.get("launch"),hypothesis=proposal.get("hypothesis","")[:240],
                       config=item.get("config"),group=item.get("group"))
        if "error" in item:
            attempt["error"] = item["error"]
            if item is history[-1] and item["phase"] in ("compile","correctness","parse"):
                attempt["failed_body"] = proposal.get("body","")[:3000]
        attempts.append(attempt)
    payload = dict(target=key,dims=list(dims),round=len(history)+1,config=list(parent.cfg),
                   group=parent.group,scope=focus,editable=editable,available={"SOURCE":"source",**choices},
                   attempts=attempts)
    if not blind:
        if repair:
            payload["repair"] = repair
        if history and "stats" in history[-1]:
            previous = history[-1]
            payload["last_trial"] = dict(vs_torch=previous["stats"]["torch"],
                  vs_opponent=previous["stats"]["vs_base"],
                  kernel_ratio=previous.get("observation",{}).get("kernel_speedup"))
    return payload
