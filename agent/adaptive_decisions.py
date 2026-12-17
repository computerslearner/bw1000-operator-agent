"""Scoped model decisions and controller-owned transforms of the three real G0s."""
import ast
import copy
import hashlib
import itertools
import math

if __package__:
    from .adaptive_policy import require, digest
    from . import adaptive_offline_edits as host
else:
    from adaptive_policy import require, digest
    import adaptive_offline_edits as host


PARAMS={
    'matmul_v1':dict(bm=[16,32,64],bn=[16,32,64],bk=[16,32,64],threads=[64,128,256],stages=[1,2]),
    'layernorm_compat_v1':dict(tile=[128,256,512,1024,4096],threads=[64,128,256,512]),
    'reduce_sum_v1':dict(rows=[1,2,4,8],tile=[128,256,512],threads=[64,128,256,512])}
STRATEGIES={'matmul_v1':['mmac_tiled'], 'layernorm_compat_v1':['row_cache','chunk_reload'],
            'reduce_sum_v1':['rows_parallel']}


def schema(task,options):
    return dict(type='object',properties=dict(choice=dict(type='string',enum=list(options)+['stop']),
                hypothesis=dict(type='string',maxLength=700)),required=['choice','hypothesis'],additionalProperties=False)


def wire_consume(task,value,options):
    if not isinstance(value,dict) or set(value)!={'choice','hypothesis'} or value['choice'] not in list(options)+['stop']:
        raise ValueError('response is not a currently legal choice ID')
    if not isinstance(value['hypothesis'],str) or len(value['hypothesis'])>700:raise ValueError('short hypothesis required')
    if value['choice']=='stop':
        return dict(strategy='stop',parameters={k:v[0] for k,v in PARAMS[task].items()},hypothesis=value['hypothesis'])
    return consume(task,dict(**options[value['choice']],hypothesis=value['hypothesis']))


def expanded_schema(task):
    return dict(type='object',properties=dict(strategy=dict(type='string',enum=STRATEGIES[task]+['stop']),
         parameters=dict(type='object',properties={k:dict(type='integer',enum=v) for k,v in PARAMS[task].items()},
                         required=list(PARAMS[task]),additionalProperties=False),
         hypothesis=dict(type='string',maxLength=700)),required=['strategy','parameters','hypothesis'],additionalProperties=False)


def consume(task,value):
    if not isinstance(value,dict) or set(value)!=set(expanded_schema(task)['required']):raise ValueError('decision schema fields differ')
    if value['strategy'] not in STRATEGIES[task]+['stop']:raise ValueError('unregistered algorithm')
    params=value['parameters']
    if not isinstance(params,dict) or set(params)!=set(PARAMS[task]):raise ValueError('decision parameter fields differ')
    if any(type(v) is not int or v not in PARAMS[task][k] for k,v in params.items()):raise ValueError('unregistered integer parameter')
    if not isinstance(value['hypothesis'],str) or len(value['hypothesis'])>700:raise ValueError('short hypothesis required')
    return value


def options(task,shape,dims,hardware,tried=(),max_choices=12):
    """Only legal joint tuples reach the wire schema. Never include an opponent's configuration."""
    candidates=[];keys=list(PARAMS[task])
    for strategy in STRATEGIES[task]:
        for values in itertools.product(*(PARAMS[task][k] for k in keys)):
            value=dict(strategy=strategy,parameters=dict(zip(keys,values)),hypothesis='legal option')
            try:prediction=validate(task,shape,dims,value,hardware)
            except ValueError:continue
            if decision_key(value) in tried:continue
            params=value['parameters'];grid=math.prod(prediction['grid_prediction']);cu=hardware.get('cu',80)
            features={('strategy',strategy),('threads',params['threads']),('grid_band',min(4,grid//cu)),
                      *[(k,v) for k,v in params.items() if k not in ('threads','bm','bn')]}
            if task=='matmul_v1':features|={('aspect',(params['bm']>params['bn'])-(params['bm']<params['bn'])),('tile_area',params['bm']*params['bn'])}
            candidates.append((value,features))
    # Stable coverage of structural features; no scores or opponent configurations participate.
    selected=[];covered=set()
    while candidates and len(selected)<max_choices:
        index=max(range(len(candidates)),key=lambda i:len(candidates[i][1]-covered))
        value,features=candidates.pop(index);selected.append({k:value[k] for k in ('strategy','parameters')});covered|=features
    return {'c'+str(i+1):v for i,v in enumerate(selected)}


def validate(task,shape,dims,decision,hardware):
    require(task,shape,dims);consume(task,decision)
    if decision['strategy']=='stop':return dict(status='stop')
    if hardware.get('wave')!=64:raise ValueError('current transforms require verified Wave64')
    p=decision['parameters'];threads=p['threads']
    if threads%64:raise ValueError('Wave64 launch required')
    if task=='matmul_v1':
        if hardware.get('static_mmac',{}).get('status')!='present':raise ValueError('verified parent MMAC path required')
        lds=2*(p['bm']*p['bk']+p['bk']*p['bn'])*p['stages']
        grid=[math.ceil(dims[0]/p['bm']),math.ceil(dims[1]/p['bn']),1]
        if p['bm']*p['bn']//threads>64:raise ValueError('fragment pressure exceeds bounded search')
        # The installed TileLang has an n_recompute path; fewer tiles than waves is not
        # universally illegal. This development menu conservatively avoids that replication.
        if p['bm']*p['bn']//256<threads//64:raise ValueError('search excludes replicated MMAC waves; not a universal compiler constraint')
    else:
        if p['tile']<threads//(p.get('rows',1)) or p['tile']%(threads//p.get('rows',1)):
            raise ValueError('tile must cover an integral parallel lane mapping')
        if task=='reduce_sum_v1':
            if threads<p['rows']*64 or threads%p['rows']:raise ValueError('at least one Wave64 per independent row')
            grid=[math.ceil(dims[0]/p['rows']),1,1]
            if grid[0]<hardware.get('cu',80):raise ValueError('row grouping would leave fewer blocks than CUs')
        else:
            grid=[dims[0],1,1]
            if decision['strategy']=='row_cache' and p['tile']!=dims[1]:raise ValueError('row cache must represent all N columns')
        # Fragments are distributed registers; this is a conservative possible reduction scratch bound.
        lds=4*(p.get('rows',1)*p['tile']+threads)
    if type(hardware.get('lds_limit')) is not int:raise ValueError('LDS limit unknown; no unbounded candidate')
    if lds>hardware['lds_limit']:raise ValueError('predicted scratch exceeds actual device limit')
    return dict(grid_prediction=grid,threads=threads,scratch_upper_bound_prediction=lds,
                prediction_only=True,grid_below_cu=math.prod(grid)<hardware.get('cu',80))


def _core(raw):
    build,kernel=host._build(raw)
    return build,kernel,'\n'.join(ast.unparse(n) for n in kernel.body)


def _row_cache():
    return '''with T.Kernel(M, threads=threads) as row:
    x_row = T.alloc_fragment((N,), 'float32')
    centered_sq = T.alloc_fragment((N,), 'float32')
    sum_frag = T.alloc_fragment((1,), 'float32')
    var_frag = T.alloc_fragment((1,), 'float32')
    for col in T.Parallel(N):
        x_row[col] = T.Cast('float32', X[row, col])
    T.reduce_sum(x_row, sum_frag, dim=0, clear=True)
    mean = sum_frag[0] / T.Cast('float32', N)
    for col in T.Parallel(N):
        delta = x_row[col] - mean
        centered_sq[col] = delta * delta
    T.reduce_sum(centered_sq, var_frag, dim=0, clear=True)
    inv = T.rsqrt(var_frag[0] / T.Cast('float32', N) + T.Cast('float32', eps))
    for col in T.Parallel(N):
        gv = T.Cast('float32', Gamma[col])
        bv = T.Cast('float32', Beta[col])
        yv = (x_row[col] - mean) * inv * gv + bv
        Y[row, col] = T.Cast('float16', yv)
'''


def _rows_parallel(rows,tile):
    return f'''with T.Kernel(T.ceildiv(M, {rows}), threads=threads) as group:
    acc = T.alloc_fragment(({rows}, {tile}), 'float32')
    red = T.alloc_fragment(({rows},), 'float32')
    T.clear(acc)
    for start in T.serial(T.ceildiv(N, {tile})):
        for r, c in T.Parallel({rows}, {tile}):
            row = group * {rows} + r
            col = start * {tile} + c
            if row < M and col < N:
                acc[r, c] = acc[r, c] + T.Cast('float32', x[row, col])
    T.reduce_sum(acc, red, dim=1, clear=True)
    for r in T.Parallel({rows}):
        row = group * {rows} + r
        if row < M:
            out[row, 0] = red[r]
'''


def render(raw,task,shape,dims,decision,hardware,source_sha256):
    """Transform the actual G0 closure. Fixed algorithms are explicitly controller contributions."""
    prediction=validate(task,shape,dims,decision,hardware)
    if decision['strategy']=='stop':return None
    if hashlib.sha256(raw.encode()).hexdigest()!=source_sha256:raise ValueError('G0 source hash differs')
    build,kernel,body=_core(raw);variant=copy.deepcopy(build);variant.name='_adaptive2_variant'
    vk=next(n for n in ast.walk(variant) if isinstance(n,ast.FunctionDef) and any(ast.unparse(d)=='T.prim_func' for d in n.decorator_list))
    p=decision['parameters'];strategy=decision['strategy'];host_edits={}
    if task=='matmul_v1':
        names={n.targets[0].id for n in host._tiles(build,kernel)}
        if names!=host.TILES:raise ValueError('real G0 host tile anchors differ')
        if 'T.gemm(' not in body:raise ValueError('real G0 matrix primitive differs')
        host_edits=dict(zip(('block_m','block_n','block_k'),(p['bm'],p['bn'],p['bk'])))
        for n in host._tiles(variant,kernel):n.value=ast.Constant(value=host_edits[n.targets[0].id])
        tree=ast.parse(body)
        if p['stages']>1:
            loops=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.iter,ast.Call)
                   and ast.unparse(n.iter.func)=='T.serial']
            if len(loops)!=1:raise ValueError('matrix K-loop anchor differs')
            loops[0].iter.func=ast.Attribute(value=ast.Name(id='T',ctx=ast.Load()),attr='Pipelined',ctx=ast.Load())
            loops[0].iter.keywords=[ast.keyword(arg='num_stages',value=ast.Constant(value=p['stages']))]
        body=ast.unparse(ast.fix_missing_locations(tree))
        host._validate_kernel(_core(raw)[2],body,dict(threads=p['threads']))
        transform='clone real G0; change existing integer tiles/launch; optionally pipeline its original K-loop; preserve verified bridge verbatim'
    elif task=='layernorm_compat_v1':
        if [a.arg for a in kernel.args.args]!=['X','Gamma','Beta','Y'] or 'T.rsqrt(' not in body:
            raise ValueError('real G0 LayerNorm ABI/statistics anchor differs')
        if strategy=='row_cache':body=_row_cache()
        else:host_edits=dict(tile=p['tile'])
        transform=('replace chunked passes with complete-row FP32 cache and centered variance; retain G0 ABI/eps/compile/rounding'
                   if strategy=='row_cache' else 'retain original G0 chunked arithmetic, set target tile and launch width together')
    else:
        if [a.arg for a in kernel.args.args]!=['x','out'] or 'T.reduce_sum(' not in body:
            raise ValueError('real G0 ReduceSum ABI/reduction anchor differs')
        body=_rows_parallel(p['rows'],p['tile'])
        transform='replace original per-row fragment by grouped row/column fragments, parallel load/accumulation and dim=1 reduction; retain G0 ABI/compile/FP32 output'
    # No model code or strings are interpolated into the generated program.
    vk.body=ast.parse(body).body
    launch=vk.body[0].items[0].context_expr
    next(k for k in launch.keywords if k.arg=='threads').value=ast.Constant(value=p['threads'])
    if task=='layernorm_compat_v1' and host_edits:
        variant.body.insert(variant.body.index(vk),ast.Assign(targets=[ast.Name(id='tile',ctx=ast.Store())],value=ast.Constant(value=p['tile'])))
    original=ast.parse(raw)
    if any(n.name.startswith('_adaptive2_') for n in ast.walk(original) if isinstance(n,ast.FunctionDef)):
        raise ValueError('reserved target wrapper name')
    next(n for n in original.body if isinstance(n,ast.FunctionDef) and n.name=='build').name='_adaptive2_fallback'
    original.body.append(variant)
    original.body.extend(ast.parse(f'''def build(*dims, block=256, threads=128):
    if dims == {tuple(dims)!r}:
        return _adaptive2_variant(*dims, block=block, threads=threads)
    return _adaptive2_fallback(*dims, block=block, threads=threads)
''').body)
    text=ast.unparse(ast.fix_missing_locations(original))+'\n'
    ast.parse(text)
    return dict(source=text,source_sha256=hashlib.sha256(text.encode()).hexdigest(),decision=decision,
                prediction=prediction,controller_transform=transform,template_sha256=hashlib.sha256(Path_bytes()).hexdigest(),
                model_contribution='strategy and legal mapping parameters; no model-authored kernel code',
                g0_sha256=source_sha256,target=shape,target_dims=list(dims))


def Path_bytes():
    from pathlib import Path
    return Path(__file__).read_bytes()


def decision_key(value):return digest({k:value[k] for k in ('strategy','parameters')})


def feedback(history,parent,g0):
    out=[]
    for row in history:
        item={k:row[k] for k in ('round','phase','decision','error','candidate','source_origin') if k in row}
        item.update(parent_after=parent,parent_is_G0=parent==g0)
        if row.get('pair'):
            v=next(iter(row['pair']['summary']['shapes'].values()));ratio=v['speedup']
            item.update(compared_parent=row['parent'],faster='candidate' if ratio>1 else 'parent',
                        candidate_time_change_percent=(1/ratio-1)*100,speedup_parent_over_candidate=ratio,
                        accepted_as_parent=row['candidate']==parent,noise_iqr=max(v[k]['relative_iqr'] for k in ('candidate','reference')))
        if row.get('numeric_examples'):item['numeric_examples']=row['numeric_examples'][:1]
        out.append(item)
    return out


SYSTEM='''你是BW1000硬件感知结构化决策Agent，只返回schema JSON，不输出源码。
选择legal_choices中一个choice ID（或stop），hypothesis简短说明算法、形状、复用与并行平衡，以及什么测量会推翻假设。choice的整套参数已联合验合法，不能自行拼凑参数。控制器按公开的变换语义生成目标形状版本，其他形状回退G0。
合法集合由实际父版形状、Wave64、grid、MMAC和资源约束产生；不根据未测occupancy或带宽虚构结论。LDS预测不等于实测。
LayerNorm row_cache缓存所有N列并做FP32中心化方差；chunk_reload保留原分块重读。ReduceSum rows_parallel按行独立分组、列并行归约，无整行串行路线。MatMul保留真实G0矩阵桥接，只调整tile/线程/K-loop流水。
次轮必须读feedback中的faster、candidate_time_change_percent、parent_is_G0和尝试路径。正time_change表示候选更慢，不能称提速。可选择不同合法结构或参数；禁止重复decision及设备图；没有依据或空间则stop。不提供外部对照实现或成绩。'''
