"""Use a masked catalog here so the test does not depend on a particular templated route."""
import pytest
from unittest.mock import patch
from agent import hip_forge_search as search
from agent.hip_forge_actions import actions, materialize_action, proposal_schema
from optimization.hip_geometry_routing import group_shapes,variant_for
from optimization.hip_safe_baseline import build_safe_portfolio
from optimization.hip_v7_preflight import preflight_hip_variant_v7


def test_joint_without_skeleton():
    port = build_safe_portfolio("silu_fp16_dev_v1")
    channel = "custom_hip_patch/launch_body"
    with patch("agent.hip_forge_actions.catalog", return_value={}):
        def available(arm, history=()):
            return search.hw_menu(port,actions(port,arm,hardware=True),history,stage=1,arm=arm)
        rid = next(iter(group_shapes(port)))
        for arm in ("M","F","S"):
            assert channel in available(arm)[rid] and "custom_hip_patch" in available(arm)[rid]
        assert not available("K")[rid]
        row = dict(action="custom_hip_patch",mechanism=channel,target=rid)
        assert channel not in available("M",[row])[rid]
        assert "custom_hip_patch" in available("M",[row])[rid]
        assert "device_helpers" not in proposal_schema(port.task_key,channel,"ticket")["properties"]
        parent = variant_for(port,rid)
        lock = dict(context=dict(arm="M",planner="hw_bottleneck"),mechanism=channel,regime=rid,
                    parent_bundle="root",source=parent.source_sha256,round=1)
        reply = dict(ticket="ticket",action="custom_hip_patch",steps="reblock",risk="bounds",
                     kernel_body=parent.hip_source.split("{",1)[1].rsplit("}",1)[0],
                     grid_x_expr="ceildiv(HIP_NUMEL,128)",grid_y_expr="1",grid_z_expr="1",
                     block_x=128,block_y=1,block_z=1,shared_bytes_expr="0")
        var, _ = materialize_action(port,lock,reply,tag="ticket",attempt=0,arm="M")
        assert var.launch_spec.block == (128,1,1)
        assert preflight_hip_variant_v7(port.abi,var,group_shapes(port)[rid]).passed
        for bad in (dict(device_helpers="anything"), dict(kernel_body="} {")):
            with pytest.raises(ValueError):
                materialize_action(port,lock,{**reply,**bad},tag="ticket",attempt=0,arm="M")
