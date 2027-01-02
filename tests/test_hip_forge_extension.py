"""Exercise the same task and packaging interfaces from a separate, new deployment."""
import os
from pathlib import Path
import subprocess
import sys

from runner.contract import ROOT


def test_public_extension_deployment(tmp_path):
    from scripts.hip_forge_extension import stage
    dest = tmp_path/"independent"/"repo"
    stage(dest)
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
    subprocess.run([sys.executable,"-B","-c",script],check=True,cwd=dest,
                   env=dict(os.environ,PYTHONPATH=str(dest),OMP_NUM_THREADS="1"))
    assert (ROOT/"tasks/task_catalog.json").read_bytes() != (dest/"tasks/task_catalog.json").read_bytes()
