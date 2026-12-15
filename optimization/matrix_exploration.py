"""Bounded single-launch branch control. Performance is never needed for blind proposals."""
import ast
import math
import textwrap

from optimization.matrix_actions import fingerprint, strategy
from optimization.body_edit import validate


def normalize_zero(body):
    """Adapt only T.cast(0, 'float16') to the accepted dtype-first spelling."""
    if not isinstance(body,str) or not body.isascii() or len(body)>6000:
        raise ValueError("expected a short ASCII loop")
    code = textwrap.dedent(body).strip()
    if "T.cast" not in code:
        return code
    tree = ast.parse(code)
    for call in ast.walk(tree):
        if not isinstance(call,ast.Call) or ast.unparse(call.func)!="T.cast":
            continue
        if (call.keywords or len(call.args)!=2 or not all(isinstance(x,ast.Constant) for x in call.args)
                or type(call.args[0].value) is not int or call.args[0].value!=0
                or call.args[1].value!="float16"):
            raise ValueError("use T.Cast('float16', value), dtype first")
        call.func.attr = "Cast"
        call.args.reverse()
    return ast.unparse(tree)


def partition(dims, cfg, interior, fringe):
    """Construct a disjoint full-tile and one-element fringe partition.

    The protected epilogue adds K[-1] once and bounds the single final store.
    """
    m,n,k = dims
    bm,bn,bk,_ = cfg
    if min(m//bm,n//bn,k//bk) < 1 or (m%bm,n%bn,k%bk) != (1,1,1):
        raise ValueError("requires one tail row, column and K")
    loops = []
    for body in (interior,fringe):
        body = validate(body,True)
        tree = ast.parse(body)
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.For):
            raise ValueError("one K loop per region")
        loop = tree.body[0]
        if (loop.iter.func.attr not in ("serial","Pipelined")
                or len(loop.iter.args)!=1 or ast.unparse(loop.iter.args[0])!="steps"
                or len([x for x in ast.walk(loop) if isinstance(x,ast.Call) and x.func.attr=="gemm"])!=1
                or not isinstance(loop.body[-1],ast.Expr)
                or not isinstance(loop.body[-1].value,ast.Call)
                or loop.body[-1].value.func.attr!="gemm"):
            raise ValueError("each region needs all K tiles and one final gemm per tile")
        loops.append(textwrap.indent(body,"    "))
    return validate("if by < m // bm and bx < n // bn:\n"+loops[0]+"\nelse:\n"+loops[1],True)


def single_launch(graph,dims,cfg):
    bm,bn,_,nt = cfg
    m,n,_ = dims
    if len(graph["calls"])!=1 or graph["workspace"]!=[]:
        raise ValueError("unexpected launch or workspace")
    call = graph["calls"][0]
    if (call["grid"] != [math.ceil(n/bn),math.ceil(m/bm),1] or call["block"] != [nt,1,1]
            or not 0 <= call["shared"] <= 65536):
        raise ValueError("execution geometry differs from proposal")
    return dict(grid=call["grid"],block=call["block"],lds=call["shared"])


def repair_hint(body,detail,stats,ratio):
    """Name a single falsifiable intervention, supported by this candidate only."""
    if stats["vs_base"]>=1.03 or stats["iqr"]>.10:
        return None
    mechanism = strategy(body)
    if (ratio and 0<ratio<.97 and abs(ratio-stats["vs_base"])<.05
            and mechanism["loop"]=="pipeline" and not mechanism["copies"]):
        return "核时退化与完整调用一致。保留边缘分支和流水，把主区逐元素读取改为连续切片T.copy，检验核时能否恢复。"
    if detail["lds"] and mechanism["shared"]:
        return "已实际使用LDS。尝试只暂存一个复用的操作数，另一侧直接加载，检验能否减少搬运。"
    if not mechanism["interior_branch"]:
        return "内区与边缘共用加载路径。保持当前访存设计，把条件移至K循环外，单独处理边缘。"
    return None


def next_parent(root, history, arm):
    if arm not in ("blind","feedback","greedy") or len(history)>3:
        raise ValueError("unknown policy or budget exhausted")
    leader = parent = root
    used = set()
    for i,row in enumerate(history):
        if row["parent"]!=parent or row["opponent"]!=leader:
            raise ValueError("wrong parent or direct opponent")
        graph = row.get("graph")
        fresh = bool(graph and graph not in used and row.get("correct"))
        if fresh:
            used.add(graph)
        stats = row.get("stats")
        stable = bool(fresh and stats and 0<=stats["iqr"]<=.10 and
                      math.isfinite(stats["vs_base"]) and stats["vs_base"]>0)
        if stable and stats["vs_base"]>=1.03:
            leader = row["candidate"]
        if arm=="blind":
            parent = row["candidate"] if i==0 and fresh and row["structural"] else root
        elif (arm=="feedback" and stable and row["structural"] and row.get("repair")
              and parent==row["opponent"] and row["candidate"]!=leader):
            parent = row["candidate"]
        else:
            parent = leader
    return parent,leader


def feedback_view(history,arm):
    if arm not in ("blind","feedback","greedy"):
        raise ValueError("unknown arm")
    visible = []
    for row in history:
        item = {k:row[k] for k in ("proposal","error","config") if k in row}
        if arm!="blind" and "stats" in row:
            stats = row["stats"]
            item.update(vs_torch=stats["torch"],vs_opponent=stats["vs_base"],
                        observation=row.get("observation","unknown"))
        visible.append(item)
    return visible


def structural(before,after,cfg):
    if fingerprint(cfg,before)==fingerprint(cfg,after):
        return False
    def accesses(body):
        return sorted(ast.dump(n.slice) for n in ast.walk(ast.parse(body))
                      if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name)
                      and n.value.id in ("A","B"))
    return strategy(before)!=strategy(after) or accesses(before)!=accesses(after)
