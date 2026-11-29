"""Read lexical allocation facts without importing or executing candidate Python."""
import ast
import operator
from analysis.lifetimes import DTYPES,Lifetime,summarize

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,
     ast.LShift:operator.lshift}


def constant(node,env):
    if isinstance(node,ast.Constant) and type(node.value) is int:
        value=node.value
    elif isinstance(node,ast.Name) and node.id in env:
        value=env[node.id]
    elif isinstance(node,ast.BinOp) and type(node.op) in OPS:
        left,right=constant(node.left,env),constant(node.right,env)
        if isinstance(node.op,ast.LShift) and not 0<=right<=30:
            raise ValueError("unsupported shift")
        value=OPS[type(node.op)](left,right)
    elif isinstance(node,ast.Call) and not node.keywords:
        if isinstance(node.func,ast.Name) and node.func.id in ("max","min"):
            value=(max if node.func.id=="max" else min)(constant(v,env) for v in node.args)
        elif isinstance(node.func,ast.Attribute) and node.func.attr=="bit_length" and not node.args:
            value=constant(node.func.value,env).bit_length()
        elif isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=="T" and node.func.attr=="ceildiv" and len(node.args)==2:
            a,b=(constant(v,env) for v in node.args);value=(a+b-1)//b
        else:
            raise ValueError("expression is not a supported constant")
    else:
        raise ValueError("expression is not a supported constant")
    if type(value) is not int or abs(value)>2**40:
        raise ValueError("logical extent exceeds extraction bound")
    return value


def extract(files,shape_env):
    lives=[];unresolved=[];mentions={}
    def visit(function,env,path):
        def assigned(body):
            return {n.id for stmt in body for n in ast.walk(stmt) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        def scan(body,local):
            for node in body:
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    visit(node,local,path)
                    continue
                if isinstance(node,ast.If):
                    left=scan(node.body,dict(local))
                    right=scan(node.orelse,dict(local))
                    local={k:v for k,v in left.items() if k in right and right[k]==v}
                    continue
                if isinstance(node,(ast.With,ast.For,ast.While)):
                    inner=dict(local)
                    if isinstance(node,ast.For):
                        for name in assigned([node.target]):inner.pop(name,None)
                    scan(node.body,inner)
                    scan(getattr(node,"orelse",[]),dict(local))
                    for name in assigned(node.body+getattr(node,"orelse",[])):local.pop(name,None)
                    continue
                if not isinstance(node,ast.Assign) or len(node.targets)!=1 or not isinstance(node.targets[0],ast.Name):
                    continue
                name=node.targets[0].id
                value=node.value
                if isinstance(value,ast.Call) and isinstance(value.func,ast.Attribute) and isinstance(value.func.value,ast.Name) and value.func.value.id=="T" and value.func.attr in ("alloc_shared","alloc_fragment","alloc_local"):
                    storage,unit={"alloc_shared":("shared","block"),"alloc_fragment":("fragment","block"),
                                  "alloc_local":("private_logical","thread")}[value.func.attr]
                    shape=dtype=None
                    try:
                        shape=tuple(constant(v,local) for v in value.args[0].elts)
                        if any(v<=0 for v in shape):raise ValueError("nonpositive allocation")
                    except (ValueError,TypeError,AttributeError,IndexError,ZeroDivisionError):
                        unresolved.append(f"{path}:{function.name}:{name}:shape")
                    if len(value.args)>1 and isinstance(value.args[1],ast.Constant) and value.args[1].value in DTYPES:
                        dtype=value.args[1].value
                    uses=[n.lineno for n in ast.walk(function) if isinstance(n,ast.Name) and n.id==name and n.lineno>=node.lineno]
                    identity=f"{path}:{function.name}:{name}"
                    lives.append(Lifetime(identity,shape,dtype,storage,unit,node.lineno,max(uses,default=node.lineno),
                                 "source_line","source_lexical"))
                    mentions[identity]=len(uses)
                else:
                    try:local[name]=constant(value,local)
                    except (ValueError,TypeError,AttributeError,ZeroDivisionError,IndexError):local.pop(name,None)
            return local
        scan(function.body,dict(env))
    for path,content in sorted(files.items()):
        if not path.endswith(".py"):continue
        tree=ast.parse(content.decode(),filename=path)
        for function in tree.body:
            if isinstance(function,ast.FunctionDef):visit(function,shape_env,path)
    result=summarize(lives)
    return {"schema_version":1,"evidence_level":"source_lexical",**result,
            "syntactic_mentions":mentions,"unresolved":unresolved,
            "unknown":["dynamic_path_liveness","private_register_liveness","physical_dram_bytes","recomputability"],
            "meaning":"last textual mention bounds; branches, aliasing and loop iteration order are not proven"}
