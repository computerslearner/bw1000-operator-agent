"""Decisions are edits to the incumbent. Blind prompts share the same static inputs."""
from dataclasses import replace
from agent.advisor import Advisor
from agent.generation import read
from agent.source_scoring import receipt
from agent.v2_suite import CONFIG, service
from optimization.inherited_program import mapping, MATRIX
from optimization.inherited_rows import options as actions
from optimization.grid_edit import verified_expression
from runner.process import save

SYSTEM = """你是 BW1000 多轮优化工程师。目标为缩短完整调用，三窗均严格超过 PyTorch 1.5 倍。对G0只需稳定改善。
edits只输出每个形状的动作编号。reason只写最关键的一个形状的一句预测，限60字。已达标且难以再改善可 KEEP。不要编造计数器。
MMAC 名称为 mm行x列xK_线程_加载方式。direct=片段直读，lds=共享内存复用，pipe=两级流水，peel=最后一项单独FP32累加。
尺寸均为 M,N,K。网格少于80时，检查32x64、64x32和64x64小块的CU覆盖及复用。长K吞吐形状优先保留有效分块，试lds或pipe。
load_* 只在当前最优版本上修改搬运，bk* 只改K。非整除形状优先减小填充和分支代价。融合必须保留两次FP16舍入。
逐元素 tTvV 表示T线程每线程V元素。rowT为整行归约，rRtT为每块R行每行T线程。groupRxT表示每块缓存R行，每行T线程，dual双独立累加，packed向量化。按已测性能缩小搜索，不重复失败方向。
反馈按形状给出[相对PyTorch、相对当前赢家、实际块数、决策状态]。比值越高越好。只有新一轮测量才能证明假设。"""


def matrix_options(shape, fused):
    m,n,k = shape
    if min(m,n) < 32 or k < 16:
        return []
    if k%32 or m%64 or n%64:
        choices = ["64x64x32_256_direct", "64x64x32_128_peel", "32x64x16_128_direct",
                   "64x32x32_128_peel", "64x64x16_256_lds", "32x64x32_128_peel",
                   "64x64x16_128_pipe", "64x32x16_128_direct"]
    elif m*n >= 1024**2:
        choices = ["128x128x32_256_lds", "64x64x32_256_pipe", "128x128x16_256_pipe",
                   "128x64x32_256_pipe", "64x128x32_256_pipe", "64x64x32_128_lds",
                   "128x128x32_256_pipe", "128x128x16_256_lds"]
    else:
        choices = ["32x64x32_128_direct", "64x64x32_128_direct","64x64x32_256_pipe",
                   "64x32x32_128_direct", "64x64x32_128_lds","32x64x32_128_pipe",
                   "64x32x32_128_pipe","64x64x16_256_direct","32x64x16_128_direct",
                   "64x64x32_256_direct","64x64x64_256_direct","64x64x16_128_pipe"]
    return ["mm"+s for s in choices if mapping("mm"+s).allowed(shape,fused)]


def menu(task, dims, start, turns):
    result = {}
    for k, values in dims.items():
        if task in MATRIX:
            names = matrix_options(values, task=="matmul_bias_silu_v1")
            if names and start[k] != "G0":
                names.extend(["load_lds","load_pipe","load_direct","bk16","bk32","bk64"])
        else:
            names = list(actions(task, values))
        tried = {h["edits"].get(k) for h in turns}
        remaining = [a for a in names if a != start[k] and a not in tried]
        if remaining:
            result[k] = remaining + ["KEEP"]
    return result


def resolve(task, dims, parent, edits):
    """No feedback reaches the blind model through filtered options."""
    result = parent.copy()
    for k, edit in edits.items():
        if edit == "KEEP":
            continue
        if task in MATRIX:
            if edit.startswith(("load_", "bk")):
                prior = mapping(parent[k])
                cfg = (replace(prior, load=edit[5:]) if edit.startswith("load_")
                       else replace(prior, bk=int(edit[2:])))
            else:
                cfg = mapping(edit)
            if cfg.allowed(dims[k], task=="matmul_bias_silu_v1"):
                result[k] = edit if "@" in edit else cfg.name
        elif edit in actions(task, dims[k]):
            result[k] = edit
        else:
            raise ValueError("unknown schedule")
    return result


def payload(trial, arm, initial, current, previous, opts, facts):
    visible = dict(task=trial.task, hardware=trial.facts["hardware"],
                   shapes=trial.dims, start=initial, tried=[v["edits"] for v in previous],
                   allowed=opts)
    visible.update(seed_vs_torch=facts, g0_profile=trial.facts["profile"])
    if arm == "feedback":
        visible.update(current=current, measurements=[t["observed"] for t in previous])
    return visible


def choose(trial, folder, arm, initial, current, previous, facts):
    options = menu(trial.task, trial.dims, initial, previous)
    if not options:
        return {}
    if arm == "fixed":
        return {k: values[0] for k,values in options.items()}
    def obj(fields):
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    # The same alias has the same meaning across shapes and turns.
    table = {f"a{i}":v for i,v in enumerate(sorted({v for row in options.values() for v in row}))}
    codes = {k:[i for i,v in table.items() if v in row] for k,row in options.items()}
    fields = dict(edits=obj({k: dict(enum=v) for k,v in codes.items()}),reason=dict(type="string"))
    if trial.task in MATRIX and len(previous)==2:
        fields.update(grid_shape=dict(enum=["none",*[k for k in options if initial[k]!="G0"]]),
                      column_code=dict(type="string"))
    schema = obj(fields)
    config = dict(read(CONFIG)["model"], max_tokens=1800, thinking_token_budget=512)
    advisor = Advisor(config, system=SYSTEM, response_schema=schema)
    data = payload(trial,arm,initial,current,previous,codes,facts)
    data["dictionary"] = table
    if "grid_shape" in fields:
        data["grid_patch"] = ("允许对一个对齐形状在当前分块基础上写一行列坐标表达式来探索缓存复用。"
                              "指定grid_shape时该行覆盖该形状的菜单选择。x为列块，y为行块，nx为列块数。"
                              "仅用整数、x,y,nx,+,-,*,//,%和括号，所有中间量非负。每行必须是0到nx-1的一一映射。"
                              "column_code只填表达式，无需调整时grid_shape为none，表达式留空。")
    req, resp = folder/"request.json", folder/"response.json"
    if req.exists():
        state = read(folder/"request-state.json")
        if (read(req)!=advisor.request_data(data)
                or state["request_sha256"]!=receipt(req)["sha256"]
                or state.get("response_sha256")!=receipt(resp)["sha256"]):
            raise ValueError("unresolved or changed request")
        if state["status"]=="invalid_response":
            return {}
        if state["status"]!="parsed":
            raise ValueError("unresolved model request")
        proposal, usage = advisor.parse_response(resp.read_bytes(),req.stat().st_size)
    else:
        with service(CONFIG,str(folder)):
            try:
                proposal, usage = advisor.propose(data,folder,600)
            except ValueError:
                if resp.is_file() and read(folder/"request-state.json")["status"]=="invalid_response":
                    return {}
                raise
    edits = {k:table.get(v) for k,v in proposal["edits"].items()}
    if (set(edits) != set(options) or any(v not in options[k] for k,v in edits.items())
            or not proposal["reason"].strip()):
        return {}
    record = dict(proposal=proposal,usage=usage,request=receipt(req),response=receipt(resp))
    key = proposal.get("grid_shape","none")
    if key != "none" and key in edits and current[key]!="G0":
        cfg = mapping(current[key])
        m,n,_ = trial.dims[key]
        try:
            expr = verified_expression(proposal["column_code"],n//cfg.bn,m//cfg.bm)
            edits[key] = cfg.name+"@"+expr
        except ValueError as exc:
            record["rejected_grid_edit"] = str(exc)
            edits[key] = "KEEP"
    save(folder/"decision.json",record)
    return edits
