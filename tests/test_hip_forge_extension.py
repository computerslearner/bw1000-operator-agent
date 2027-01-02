"""Exercise the same task and packaging interfaces from a separate, new deployment."""
import os
from pathlib import Path
import subprocess
import sys

from runner.contract import ROOT


def test_public_extension_deployment(tmp_path):
    from scripts.hip_forge_extension import stage
    dest = tmp_path/"independent"/"repo"
    placements = stage(dest)
    assert {"fused_residual_layernorm_fp16_public","sdpa_fp16_public"} <= placements.keys()
    assert sorted(r["card"] for r in placements.values())==[6,6,7,7]
    assert all(r["safety"]=="q08-d-public/observations/q02" for r in placements.values())
    for name in ("device_mapping.json","environment.json","packages.txt","activate.sh"):
        assert (dest/"env"/name).read_bytes()==(ROOT/"env"/name).read_bytes()
    script = """
from agent.hip_forge_protocol import cohort, allowances
from agent.hip_forge_actions import actions
from agent.hip_forge_bottleneck import logical_work
from agent.hip_forge_search import hw_menu
from optimization.hip_safe_baseline import SPEC, build_safe_portfolio
from optimization.hip_multishape import classify_operator_shape
from optimization.shape_registry import task_shapes
from runner.task_registry import get_task_adapter
from scripts.hip_safe_baseline import prepare
from pathlib import Path
import torch
cfg = cohort()
for key, family in (("gelu_fp16_public","elementwise"),("logsoftmax_fp16_public","row_reduction")):
    rows = task_shapes(key)
    assert len(rows) == 10
    assert all(classify_operator_shape(key,r["values"])["family"] == family for r in rows)
    assert allowances(cfg,key)["search"]["requests"] > 0
    task = get_task_adapter(key)
    cases, policy = task.load_contract("all",shape_spec=SPEC)
    from runner.contract import evaluation_task
    assert evaluation_task(key,"all")[0]==cases
    assert len(cases) >= 22 and policy["tolerance"]["atol"] == task.task.atol
    assert policy["tolerance"]["version"] and policy["tolerance"]["state"] == "provisional"
    ref = task.task.reference
    dims = tuple(rows[0]["values"])
    work = logical_work(ref.reference,(torch.empty(dims,device="meta",dtype=torch.float16),))
    assert work["flops"] and work["logical_bytes"] == 4*torch.Size(dims).numel()
    if family == "row_reduction":
        assert work["terms_per_result"] == dims[-1]
    for c in (cases[0],cases[-1]):
        xs = ref.make_inputs(c)
        ref.validate_inputs(*xs)
        ys = ref.reference(*xs)
        assert torch.isfinite(ys).all() and ys.shape == xs[0].shape
    port = build_safe_portfolio(key)
    assert prepare(key,Path("../sealed")/key)["gate0"] == "passed"
    for arm in ["M","S","F","K"]:
        menu = hw_menu(port,actions(port,arm,hardware=True),[],stage=1,arm=arm)
        assert all(("custom_hip_patch/launch_body" in v) == (arm!="K") for v in menu.values())
        assert not any(m.startswith("catalog/") for v in menu.values() for m in v)
"""
    script += """
from optimization.hip_forge_envelope import extra_shapes
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_v7_preflight import preflight_hip_variant_v7
for key, ranks in (("fused_residual_layernorm_fp16_public",[2,2,1,1,2]),("sdpa_fp16_public",[3,3,3,3])):
    abi = build_task_abi_contract(key)
    assert [a.ndim for a in abi.args] == ranks
    task = get_task_adapter(key)
    ref = task.task.reference
    base = [tuple(r["values"]) for r in task_shapes(key)]
    extra = extra_shapes(key)
    assert len(set(base)) == 10 and len(set(extra)) == 7 and not set(base).intersection(extra)
    if len(abi.axes)==2:
        assert extra == extra_shapes("logsoftmax_fp16_public")
    else:
        assert len({s for _,s,_ in extra}) > 1 and any(d%8 for _,_,d in extra)
    cases, policy = task.load_contract("all",shape_spec=SPEC)
    assert len(cases)==22 and policy["tolerance"]["atol"]==task.task.atol
    for case in [cases[0],cases[-2],cases[-1],dict(zip(abi.axes,extra[0]),pattern="tail_probe")]:
        xs = ref.make_inputs(case)
        ref.validate_inputs(*xs)
        y = ref.reference(*xs)
        assert y.dtype==torch.float16 and y.shape==xs[0].shape and torch.isfinite(y).all()
        if len(xs)==4:
            x,res,g,b=xs
            expected=torch.nn.functional.layer_norm((x+res).float(),(x.shape[-1],),g.float(),b.float(),1e-5)
        else:
            expected=torch.nn.functional.scaled_dot_product_attention(*(t.float() for t in xs))
        torch.testing.assert_close(y,expected.half(),atol=task.task.atol,rtol=task.task.rtol)
        try:
            ref.validate_inputs(*xs[:-1],xs[-1].reshape(-1)[:-1])
        except ValueError:
            pass
        else:
            raise AssertionError("invalid operand shape accepted")
    port = build_safe_portfolio(key)
    assert all(not m.startswith("catalog/") for opts in hw_menu(port,actions(port,"M",hardware=True),[],stage=1,arm="M").values() for m in opts)
    result = prepare(key,Path("../sealed")/key)
    assert result["gate0"]=="passed" and result["gate1"]==result["gate2"]=="not_run"
    assert not result["ready"] and not result["formal_performance_eligible"]
    assert preflight_hip_variant_v7(abi,port.variants["__default__"],task_shapes(key),extra_probe_dims=extra).passed
"""
    subprocess.run([sys.executable,"-B","-c",script],check=True,cwd=dest,
                   env=dict(os.environ,PYTHONPATH=str(dest),OMP_NUM_THREADS="1"))
    assert (ROOT/"tasks/task_catalog.json").read_bytes() != (dest/"tasks/task_catalog.json").read_bytes()
