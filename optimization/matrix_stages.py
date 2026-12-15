"""Controller-owned two-launch MMAC plans with a single explicitly charged workspace."""
import ast
import math
import textwrap

from optimization.matrix_branch import resolve, launch


def layout(mode, dims, cfg):
    m,n,k = dims
    bm,bn,bk,nt = cfg
    if mode not in ("split","epilogue") or m%bm or n%bn or k%bk:
        raise ValueError("requires a supported aligned matrix")
    split = 2 if mode=="split" else 1
    if k%(split*bk) or m*n*split*(4 if split==2 else 2)>128*1024**2:
        raise ValueError("unpaired K or excessive workspace")
    temp = [[split*m,n],"float32" if split==2 else "float16"]
    return dict(workspace=[temp],grid=[[n//bn,m//bm*split,1],[math.ceil(m*n/256),1,1]],
                block=[[nt,1,1],[256,1,1]],args=[[0,1,3],[3,2]] if split==2 else [[0,1,4],[4,2,3]])


def verify_graph(mode,dims,cfg,graph):
    spec = layout(mode,dims,cfg)
    if (len(graph["binaries"])!=2 or len(graph["calls"])!=2
            or graph["workspace"]!=spec["workspace"]):
        raise ValueError("wrong launch count or temporary allocation")
    for i,call in enumerate(graph["calls"]):
        if (call["binary"]!=i or sorted(call["args"])!=sorted(spec["args"][i])
                or call["grid"]!=spec["grid"][i] or call["block"]!=spec["block"][i]
                or not 0<=call["shared"]<=65536):
            raise ValueError("unexpected graph topology")
    return spec


def staged(src,dims,mode):
    dims = tuple(dims)
    info = resolve(src,dims)
    cfg = launch(info)
    layout(mode,dims,cfg)
    split = mode=="split"
    if ("Bias:" in info["code"])==split:
        raise ValueError("wrong epilogue contract")
    body = info["body"]
    if split:
        # Keep the exact parent reduction loop and offset both A and B by a half K.
        tree = ast.parse(body)
        loops = [op for op in tree.body if isinstance(op,ast.For) and ast.unparse(op.target)=="ko"]
        if len(loops)!=1 or ast.unparse(loops[0].iter.args[0])!="steps":
            raise ValueError("unregistered reduction")
        loop = loops[0]
        loop.target.id = "local_k"
        loop.body.insert(0,ast.parse("ko = local_k + part * steps").body[0])
        body = ast.unparse(tree)
    macro = next(line.strip() for line in info["code"].splitlines() if "T.import_source(" in line)
    name = "_two_stage_"+mode
    nchunks = 2 if split else 1
    dtype = "float32" if split else "float16"
    more = "" if split else 'Bias:T.Tensor((n,),"float16"),'
    output = ("Y[i,j] = T.Cast('float16', W[i,j]+W[m+i,j])" if split else
              """v = T.Cast('float32',T.Cast('float16',T.Cast('float32',W[i,j])+T.Cast('float32',Bias[j])))
                    Y[i,j] = T.Cast('float16',v/(T.float32(1)+T.exp(-v)))""")
    fn = f'''def {name}(m,n,k,bm,bn,bk,nt):
    import torch
    import tilelang
    import tilelang.language as T
    steps = k//({nchunks}*bk)
    @T.prim_func
    def product(A:T.Tensor((m,k),"float16"), B:T.Tensor((k,n),"float16"),
                W:T.Tensor(({nchunks}*m,n),"{dtype}")):
        with T.Kernel(n//bn,{nchunks}*(m//bm),threads=nt) as (bx,idx):
            {macro}
            by = idx % (m//bm)
            part = idx // (m//bm)
            acc = T.alloc_fragment((bm,bn),"float32")
            T.clear(acc)
{textwrap.indent(body,"            ")}
            for i,j in T.Parallel(bm,bn):
                W[part*m+by*bm+i,bx*bn+j] = T.Cast("{dtype}",acc[i,j])
    @T.prim_func
    def finish(W:T.Tensor(({nchunks}*m,n),"{dtype}"),{more}Y:T.Tensor((m,n),"float16")):
        with T.Kernel((m*n+255)//256,threads=256) as block:
            for lane in T.Parallel(256):
                if block*256+lane < m*n:
                    i = (block*256+lane)//n
                    j = (block*256+lane)%n
                    {output}
    first = tilelang.compile(product,target={{"kind":"hcu","mcpu":"gfx936"}})
    second = tilelang.compile(finish,target={{"kind":"hcu","mcpu":"gfx936"}})
    def execute(A,B,{"Bias," if not split else ""}Y):
        W = torch.empty(({nchunks}*m,n),dtype=torch.{dtype},device=A.device)
        first(A,B,W)
        second(W,{"Bias," if not split else ""}Y)
    return execute

'''
    entry, = [f for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name=="build"]
    if not entry.args.vararg or entry.args.vararg.arg!="dims" or name in src:
        raise ValueError("expected original merged parent")
    lines = src.splitlines(True)
    lines.insert(entry.body[0].lineno-1,f"    if dims == {dims!r}:\n        return {name}(*dims,{','.join(map(str,cfg))})\n")
    lines.insert(entry.lineno-1,fn)
    result = "".join(lines)
    ast.parse(result)
    return result,cfg
