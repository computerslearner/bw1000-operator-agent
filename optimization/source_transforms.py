"""Audited mechanical transforms; every accepted edit is applied to its exact parent."""
import ast
import copy
import difflib
import hashlib

from optimization.candidates import encode_unified_diff
from runner.contract import ROOT
from runner.task_registry import get_task_adapter


def template_signature(source):
    tree=ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            if node.targets[0].id in ("STRATEGY","tile_m","tile_n","tile_k") and isinstance(node.value,ast.Constant):
                node.value=ast.Constant("<plan>")
    return hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest()


class Specialize(ast.NodeTransformer):
    def __init__(self,plan):
        self.env={"STRATEGY":plan["strategy"]}
        self.plan=plan

    def value(self,node):
        if isinstance(node,ast.Constant):return node.value
        if isinstance(node,ast.Name) and node.id in self.env:return self.env[node.id]
        if isinstance(node,(ast.Tuple,ast.List)):return tuple(self.value(x) for x in node.elts)
        raise ValueError("not a plan constant")

    def condition(self,node):
        if not isinstance(node,ast.Compare) or len(node.ops)!=1:raise ValueError("not a plan condition")
        a,b=self.value(node.left),self.value(node.comparators[0])
        op=node.ops[0]
        if isinstance(op,ast.Eq):return a==b
        if isinstance(op,ast.NotEq):return a!=b
        if isinstance(op,ast.In):return a in b
        if isinstance(op,ast.NotIn):return a not in b
        if isinstance(op,ast.Is):return a is b
        if isinstance(op,ast.IsNot):return a is not b
        raise ValueError("unsupported plan condition")

    def block(self,body):
        out=[]
        for old in body:
            new=self.visit(old)
            out.extend(new if isinstance(new,list) else [] if new is None else [new])
            if out and isinstance(out[-1],ast.Return):break
        return out

    def visit_FunctionDef(self,node):
        previous=self.env.copy()
        node.body=self.block(node.body)
        definitions={n.name:n for n in node.body if isinstance(n,ast.FunctionDef)}
        roots={n.id for stmt in node.body if not isinstance(stmt,ast.FunctionDef)
               for n in ast.walk(stmt) if isinstance(n,ast.Name)}
        needed=roots & definitions.keys()
        while True:
            more={n.id for name in needed for n in ast.walk(definitions[name]) if isinstance(n,ast.Name)} & definitions.keys()
            if more<=needed:break
            needed|=more
        node.body=[n for n in node.body if not isinstance(n,ast.FunctionDef) or n.name in needed]
        self.env=previous
        return node

    def visit_Assign(self,node):
        if len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name=="STRATEGY":node.value=ast.Constant(self.plan["strategy"])
            if name in ("tile_m","tile_n","tile_k") and self.plan.get("tile"):
                node.value=ast.Constant(self.plan["tile"]["mnk".index(name[-1])])
            node.value=self.visit(node.value)
            try:self.env[name]=self.value(node.value)
            except ValueError:
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=="compile":
                    self.env[name]="compiled kernel"
                else:self.env.pop(name,None)
            return node
        return self.generic_visit(node)

    def visit_If(self,node):
        try:return self.block(node.body if self.condition(node.test) else node.orelse)
        except (ValueError,TypeError):return self.generic_visit(node)

    def visit_IfExp(self,node):
        try:return self.visit(node.body if self.condition(node.test) else node.orelse)
        except (ValueError,TypeError):return self.generic_visit(node)

    def visit_With(self,node):
        node=self.generic_visit(node)
        loads={n.id for stmt in node.body for n in ast.walk(stmt) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}
        node.body=[stmt for stmt in node.body if not (isinstance(stmt,ast.Assign) and len(stmt.targets)==1
                   and isinstance(stmt.targets[0],ast.Name) and stmt.targets[0].id not in loads
                   and isinstance(stmt.value,ast.Call) and isinstance(stmt.value.func,ast.Attribute)
                   and stmt.value.func.attr.startswith("alloc_"))]
        return node


def specialize(source,plan):
    tree=Specialize(plan).visit(ast.parse(source))
    return ast.unparse(ast.fix_missing_locations(tree))+"\n"


def attribute(node,name):
    return isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=="T" and node.func.attr==name


def map_columns(source,tile):
    if type(tile) is not int or not 0<tile<=65536 or tile & (tile-1):
        raise ValueError("unsupported column tile")
    tree=ast.parse(source)
    kernels=[n for n in ast.walk(tree) if isinstance(n,ast.With) and len(n.items)==1 and attribute(n.items[0].context_expr,"Kernel")]
    if len(kernels)!=1:raise ValueError("requires one scalar-output kernel")
    kernel=kernels[0];call=kernel.items[0].context_expr;axes=kernel.items[0].optional_vars
    if (len(call.args)!=2 or not all(isinstance(x,ast.Name) for x in call.args)
            or not isinstance(axes,ast.Tuple) or len(axes.elts)!=2 or not all(isinstance(n,ast.Name) for n in axes.elts)):
        raise ValueError("requires a two-axis output grid")
    row,col=(n.id for n in axes.elts)
    if any(isinstance(n,ast.Name) and n.id in ("p3_lane","p3_tile") for n in ast.walk(tree)):
        raise ValueError("column mapping names already used")
    fragments={};prefix=[];compute=[]
    for stmt in kernel.body:
        if isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name) and attribute(stmt.value,"alloc_fragment"):
            if compute:raise ValueError("fragment allocation follows computation")
            shape=stmt.value.args[0]
            if not isinstance(shape,ast.Tuple) or len(shape.elts)!=1 or not isinstance(shape.elts[0],ast.Constant) or shape.elts[0].value!=1:
                raise ValueError("requires singleton fragments")
            fragments[stmt.targets[0].id]=stmt
            prefix.append(stmt)
        elif isinstance(stmt,ast.Expr) and attribute(stmt.value,"clear"):
            if compute:raise ValueError("noninitial clear cannot be moved across computation")
            prefix.append(stmt)
        else:compute.append(stmt)
    if not fragments or not compute:raise ValueError("no scalar computation to map")
    forbidden=(ast.While,ast.Break,ast.Continue,ast.Return)
    if any(isinstance(n,forbidden) or attribute(n,"alloc_shared") or (isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and (n.func.attr.startswith(("reduce_","atomic_")) or n.func.attr in ("sync_threads","tvm_storage_sync"))) for s in compute for n in ast.walk(s)):
        raise ValueError("unsupported cross-column control or reduction")
    for stmt in compute:
        for node in ast.walk(stmt):
            if isinstance(node,ast.Subscript) and isinstance(node.value,ast.Name):
                if node.value.id in fragments:
                    if not isinstance(node.slice,ast.Constant) or node.slice.value!=0:raise ValueError("fragment access is not scalar")
                elif isinstance(node.ctx,ast.Store):
                    if not isinstance(node.slice,ast.Tuple) or [ast.unparse(x) for x in node.slice.elts]!=[row,col]:
                        raise ValueError("store is not a unique output element")
    allowed={"serial","Cast","exp","sqrt","rsqrt","log","tanh","abs","min","max","float16","float32"}
    if any(isinstance(n,ast.Call) and not (isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name)
               and n.func.value.id=="T" and n.func.attr in allowed) for stmt in compute for n in ast.walk(stmt)):
        raise ValueError("column mapping cannot prove an opaque call is independent")
    casts_before=sum(attribute(n,"Cast") for n in ast.walk(tree))
    class Remap(ast.NodeTransformer):
        def visit_Subscript(self,node):
            node=self.generic_visit(node)
            if isinstance(node.value,ast.Name) and node.value.id in fragments:node.slice=ast.Name("p3_lane",ast.Load())
            return node
    compute=[Remap().visit(stmt) for stmt in compute]
    for stmt in fragments.values():stmt.value.args[0]=ast.Tuple([ast.Constant(tile)],ast.Load())
    n=copy.deepcopy(call.args[1])
    call.args[1]=ast.Call(ast.Attribute(ast.Name("T",ast.Load()),"ceildiv",ast.Load()),[n,ast.Constant(tile)],[])
    kernel.items[0].optional_vars=ast.Tuple([ast.Name(row,ast.Store()),ast.Name("p3_tile",ast.Store())],ast.Store())
    column=ast.Assign([ast.Name(col,ast.Store())],ast.BinOp(ast.BinOp(ast.Name("p3_tile",ast.Load()),ast.Mult(),ast.Constant(tile)),ast.Add(),ast.Name("p3_lane",ast.Load())))
    guarded=ast.If(ast.Compare(ast.Name(col,ast.Load()),[ast.Lt()],[copy.deepcopy(n)]),compute,[])
    loop=ast.For(ast.Name("p3_lane",ast.Store()),ast.Call(ast.Attribute(ast.Name("T",ast.Load()),"Parallel",ast.Load()),[ast.Constant(tile)],[]),[column,guarded],[])
    kernel.body=[*prefix,loop]
    casts_after=sum(attribute(n,"Cast") for n in ast.walk(tree))
    if casts_before!=casts_after:raise ValueError("rounding cast count changed")
    output=ast.unparse(ast.fix_missing_locations(tree))+"\n"
    return output,{"action":"column_mapping","column_tile":tile,"rounding_casts_before":casts_before,
                   "rounding_casts_after":casts_after,"fragment_count":len(fragments),
                   "preconditions":["single two-axis grid","singleton fragments","unique output stores","no cross-column reduction"],
                   "numerical_effect":"per-element operation and cast order preserved; device checks required"}


def apply(store,task,parent,plan,action,*,column_tile=None):
    entry=parent.manifest["entry"]
    if len(parent.files)!=1:raise ValueError("transform requires a single self-contained module")
    source=parent.files[entry].decode()
    if action=="storage_strategy":
        from analysis.lifecycle_models import get_model
        from optimization.plans import CandidatePlan
        CandidatePlan.from_dict(plan)
        model=get_model(task)
        if model is None or plan["strategy"] not in model.strategies:
            raise ValueError("task has no audited transform for the requested storage strategy")
        template=ROOT/get_task_adapter(task).default_source
        if template_signature(source)!=template_signature(template.read_text()):
            raise ValueError("source does not match audited multistrategy scaffold")
        revised=specialize(source,plan)
        proof={"action":action,"target_strategy":plan["strategy"],"template_sha256":hashlib.sha256(template.read_bytes()).hexdigest(),
               "numerical_effect":"specialize audited branches; keep existing rounding operations"}
    elif action=="column_mapping":
        revised,proof=map_columns(source,column_tile)
    else:raise ValueError("unknown source transform")
    if revised==source:raise ValueError("transform produced no source change")
    patch=encode_unified_diff(difflib.unified_diff(source.splitlines(True),revised.splitlines(True),
                                                  fromfile="a/"+entry,tofile="b/"+entry))
    child=store.apply(task,parent.id,patch)
    return child,{**proof,"parent":parent.id,"candidate":child.id,"manifest_sha256":child.manifest_sha256,
                  "files":child.manifest["files"],"patch_sha256":hashlib.sha256(patch).hexdigest()}


def propose_columns(candidate,evidence,shape,tiles,logical_target_bytes):
    if evidence["candidate"]!=candidate.id or evidence["manifest_sha256"]!=candidate.manifest_sha256:
        raise ValueError("source proposal evidence belongs to another candidate")
    compiled=evidence.get("compiled_graph")
    if compiled is None or len(compiled["launches"])!=1 or compiled["launches"][0]["total_blocks"]!=shape[0]*shape[1]:
        raise ValueError("column proposal requires the observed scalar-output grid")
    declarations=evidence["source_lexical"]["lifetimes"]
    fragments=[r for r in declarations if r["storage"]=="fragment"]
    if not fragments or any(r["bytes"] is None or r["shape"]!=[1] for r in fragments):
        raise ValueError("column proposal needs known singleton fragment payloads")
    payload=sum(r["bytes"] for r in fragments)
    proposals=[]
    for tile in tiles:
        _,preconditions=map_columns(candidate.files[candidate.manifest["entry"]].decode(),tile)
        proposals.append({**preconditions,"expected_grid_blocks":shape[0]*((shape[1]+tile-1)//tile),
            "expected_declared_fragment_bytes_per_block":payload*tile,
            "logical_target_satisfied":payload*tile<=logical_target_bytes})
    eligible=[r for r in proposals if r["logical_target_satisfied"]]
    selected=min(eligible or proposals,key=lambda r:(r["expected_grid_blocks"],r["column_tile"]))
    return {"parent":candidate.id,"source_manifest_sha256":candidate.manifest_sha256,
        "evidence_scope":"compiled grid plus lexical singleton fragment declarations",
        "parent_grid_blocks":compiled["launches"][0]["total_blocks"],
        "parent_declared_fragment_bytes_per_block":payload,"logical_target_bytes":logical_target_bytes,
        "proposals":proposals,"recommended_tile":selected["column_tile"],
        "unknown":["physical_registers","occupancy","hardware_storage_limit"],
        "decision":"reduce output grid while bounding logical declaration payload; all configured tiles remain eligible for validation"}
