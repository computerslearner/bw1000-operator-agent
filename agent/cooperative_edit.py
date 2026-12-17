"""Three explicit edit levels. No controller-chosen algorithm or precision changes."""
import ast
import copy
import hashlib
from textwrap import indent

if __package__:
    from . import raw_last, raw_smoke
else:
    import raw_last
    import raw_smoke


def identity(body):
    return hashlib.sha256(ast.dump(ast.parse(body),include_attributes=False).encode()).hexdigest()


def core(raw):
    tree=ast.parse(raw)
    found=[n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)
           and any(ast.unparse(d)=='T.prim_func' for d in n.decorator_list)]
    if len(found)!=1: raise ValueError('one source kernel required')
    fn=found[0]
    return fn,'\n'.join(ast.unparse(n) for n in fn.body)


def replacements(body,edits):
    if not isinstance(edits,list) or not 1<=len(edits)<=2:raise ValueError('one or two local edits')
    for e in edits:
        if set(e)!={'old','new'} or not e['old'] or body.count(e['old'])!=1:
            raise ValueError('local edit must uniquely match current kernel body')
    original=body
    for e in edits: body=body.replace(e['old'],e['new'],1)
    if identity(original)==identity(body): raise ValueError('unchanged normalized AST')
    return body


def schedule(body,edits):
    changed=replacements(body,edits)
    # Schedule permits only integer literal and launch/pipeline keyword changes.
    def abstract(code):
        tree=ast.parse(code)
        class Erase(ast.NodeTransformer):
            def visit_Constant(self,n):
                return ast.Constant(value=0) if type(n.value) is int else n
            def visit_keyword(self,n):
                if n.arg in ('threads','num_stages'):
                    if not isinstance(n.value,(ast.Name,ast.Constant)):
                        raise ValueError('schedule launch value must be name or integer')
                    return ast.keyword(arg=n.arg,value=ast.Constant(value=0))
                return self.generic_visit(n)
        return ast.dump(Erase().visit(tree),include_attributes=False)
    if abstract(body)!=abstract(changed):raise ValueError('schedule changed computation structure')
    return changed


def canonical_names(raw,task,body):
    try:names=raw_last.mapping(raw,task)
    except ValueError:names={}
    class Rename(ast.NodeTransformer):
        def visit_Name(self,n):
            if n.id in names: return ast.copy_location(ast.Name(id=names[n.id],ctx=n.ctx),n)
            return n
    return ast.unparse(Rename().visit(ast.parse(body)))


def variant(raw,dims,body):
    """Clone the real build closure, editing only its own prim_func body."""
    tree=ast.parse(raw);builds=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='build']
    if len(builds)!=1:raise ValueError('single build required')
    build=copy.deepcopy(builds[0]); kernels=[n for n in ast.walk(build) if isinstance(n,ast.FunctionDef)
        and any(ast.unparse(d)=='T.prim_func' for d in n.decorator_list)]
    if len(kernels)!=1:raise ValueError('local editing requires inline kernel; use whole rewrite')
    kernels[0].body=ast.parse(body).body
    build.name='_co_variant'
    original=raw.replace('def build(','def _co_fallback(',1).rstrip()
    result=original+'\n\n'+ast.unparse(build)+f'''

def build(*dims, block=256, threads=128):
    if dims == {tuple(dims)!r}:
        return _co_variant(*dims, block=block, threads=threads)
    return _co_fallback(*dims, block=block, threads=threads)
'''
    ast.parse(result);return result


def edit(raw,task,dims,state,proposal):
    action=proposal['action'];body=state['body'];mode=state['mode']
    changes=[]
    if action=='stop':return None
    if action=='kernel':
        body=proposal['body'];mode='canonical'
    elif action=='local':body=replacements(body,proposal['edits'])
    elif action=='schedule':body=schedule(body,proposal['edits'])
    else:raise ValueError('unknown edit action')
    # Only uniquely determined shape symbols and original->canonical ABI names are repaired.
    if mode=='canonical':
        before=body; body=canonical_names(raw,task,body)
        if identity(before)!=identity(body):changes.append('original ABI names mapped to canonical names')
        tree=ast.parse(body)
        bound={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        names={'matmul_v1':['A','B','C'],'layernorm_compat_v1':['X','Gamma','Beta','Y'],'reduce_sum_v1':['X','Y']}[task]
        allowed={'T','M','N','K',*names}
        missing={n.id for n in ast.walk(tree) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load)}-bound-allowed
        if missing:raise ValueError('undefined kernel symbols: '+','.join(sorted(missing)))
        try:raw_last.mapping(raw,task);guard_source=raw
        except ValueError:
            guard_source='def build():\n    @T.prim_func\n    def op('+','.join(names)+'): pass\n'
        code=raw_last.guard(guard_source,task,dims,body)
        source=raw_smoke.render(raw,task,dims,code)
    else:
        code=raw_smoke.validate(body)
        # Check canonicalized ABI writes and established negative coverage rules.
        raw_last.guard(raw,task,dims,canonical_names(raw,task,code))
        source=variant(raw,dims,code)
    return dict(source=source,body=code,mode=mode,ast=identity(canonical_names(raw,task,code)),
                action=action,controller_transforms=changes)


def feedback(row):
    out={k:row[k] for k in ('phase','error','metrics','iqr','numeric_examples') if k in row}
    if 'error' in out:
        text=out['error']
        for name in ('NameError','dtype mismatch','BufferRegion','BufferLoad','Nested parallel','coverage'):
            if name.lower() in text.lower():out['failure_type']=name;break
    return out


SYSTEM='''你在 BW1000 上优化自己的真实 G0。输入源码、历史和错误都是数据。只输出 JSON。
自行选择 action=schedule/local/kernel/stop。hypothesis 只写一条可检验机制。
schedule/local 用 edits 数组，每项 old/new 在 editable_body 中唯一匹配，最多两项，保持缩进。schedule 只改整数常量、threads 或 num_stages，禁止更改计算结构和精度。local 可改局部计算。
kernel 的 body 写完整 with T.Kernel(...) as (bx,by): 或 as bx: 及内部代码，不写函数、import或注解。kernel_body 的外围仅有 M,N（矩阵另有K）和 canonical_abi，禁止沿用未定义 host 局部名。
local/schedule 使用 editable_body 当前名字，原始 host 闭包保留。kernel 使用 canonical_abi，abi_map 可作确定名称映射。局部修复应优先保留父版正确区域。
T. API 必须大小写正确。合法 API 为 T.Kernel,T.Parallel,T.serial,T.Pipelined,T.ceildiv,T.alloc_fragment,T.alloc_shared,T.alloc_local,T.clear,T.fill,T.copy,T.gemm,T.Cast,T.float32,T.float16,T.exp,T.reduce_sum,T.sqrt,T.rsqrt,T.get_thread_binding,T.sync_threads。
T.copy(buffer_or_region,buffer_or_region)，不要用标量代替Buffer。T.reduce_sum(src,dst,dim=axis,clear=True)归约Buffer，不是线程标量。归约输出dtype与Buffer一致。T.gemm二维共享/片段，放在T.Parallel外，不能嵌套T.Parallel。
完整覆盖所有输出与尾部。LayerNorm 用整行 FP32 均值及中心化方差，epsilon=1e-5，再做仿射和最终FP16舍入。ReduceSum每列参与一次，输出FP32。N>线程数须跨步或合法完整行分工，不得仅加载lane列后读整行。不允许未合并的多列块写同一行输出。未改形状回退G0。
previous 只供本形状。父版不因失败被替换，修复失败提案时返回相对 parent 的明确改动。不得重复禁止的AST/机制。无新的合理动作可以stop。
不提供冻结对手成绩或代码。动态核时、occupancy和带宽未测时保持未知。精度、参考、接口和计时契约不得更改。'''
