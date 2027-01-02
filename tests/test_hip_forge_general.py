from types import SimpleNamespace

import pytest

from agent import hip_forge_actions as actions
from agent.hip_forge_bottleneck import logical_work
from optimization.hip_multishape import classify_operator_shape


def test_generic_and_contract_routing():
    assert classify_operator_shape("external_example",[11,29])["family"]=="generic"
    layout=dict(axes=["rows","cols"],input_axes=[["rows","cols"]],output_axes=["rows","cols"],
                contiguous=True,reduction_axes=[])
    def route(sig):
        return classify_operator_shape("external_example",[11,29],contract=sig)["family"]
    assert route(layout)=="elementwise"
    assert route(dict(layout,reduction_axes=["cols"]))=="row_reduction"
    assert route(dict(layout,contiguous=False))=="generic"
    sig=dict(axes=["row","col","inner"],input_axes=[["row","inner"],["inner","col"]],
             output_axes=["row","col"],contiguous=True,reduction_axes=["inner"])
    assert classify_operator_shape("external_example",[21,35,30],contract=sig)["family"]=="gemm_2d"


def test_catalog_absent(monkeypatch):
    p=SimpleNamespace(task_key="external_example")
    monkeypatch.setattr(actions,"group_shapes",lambda p: {"whole":[]})
    monkeypatch.setattr(actions,"variant_for",lambda p,r:SimpleNamespace(primitive_id="generated_c0_body_scaffold",
                                                                      hip_source=""))
    assert actions.actions(p,"K")=={"whole":[]}
    assert "custom_hip_patch" in actions.actions(p,"M")["whole"]


def test_elementary_fx_and_unknown_math():
    torch=pytest.importorskip("torch")
    x=torch.empty((8,33),device="meta")
    for f in [lambda x: torch.where(x>0, torch.erf(x),x.sin().cos()),
              lambda x: torch.nn.functional.gelu(x.pow(2)).tanh().clamp(-1,1),
              lambda x: torch.var(x,dim=-1),
              lambda x: x.amax(-1)+x.amin(-1),
              lambda x: x.max(-1).values-x.min(-1).values]:
        result=logical_work(f,(x,))
        assert result["flops"]>0 and result["logical_input_bytes"]==8*33*4
    result=logical_work(lambda x: torch.cosh(x),(x,))
    assert result["flops"] is None and result["logical_bytes"]==8*33*8
    def branch(x):
        return x if x.ndim==2 else x.flatten()
    unknown=logical_work(branch,(x,))
    assert unknown["flops"] is None and unknown["logical_bytes"]==8*33*8
