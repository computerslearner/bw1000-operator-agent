from dataclasses import replace

import pytest

from agent.hip_forge_generation import digest
from optimization.hip_safe_baseline import build_safe_portfolio
from optimization.shape_registry import task_shapes
from agent.hip_forge_protocol import cohort


def resources(**kw):
    return dict(dict(wavefront_size=64,max_flat_workgroup_size=1024,vgpr_spill_count=0,
                     sgpr_spill_count=0,group_segment_fixed_size=0), **kw)


def test_development_expansion_is_read_only_and_pinned_to_terminal_receipt(tmp_path):
    from scripts.hip_forge_expand import reload_store
    from agent.hip_forge_generation import save
    from agent.hip_forge_runtime import sha
    root=tmp_path/"first/observations/q07/key-d0-HW"
    ctx=dict(arm="M2",task_key="key",index=0,commit="original",thinking="off")
    save(tmp_path/"first/deployment.json",dict(commit=ctx["commit"]))
    save(root/"result.json",dict(context=ctx))
    pin=sha(root/"result.json")
    store=reload_store(root,ctx,pin,tmp_path/"independent/repo")
    assert store.directory==tmp_path/"first/repo/results/source_candidates"
    assert not store.directory.exists()
    for meta,stamp in [(ctx,"wrong"),(dict(ctx,arm="M"),pin),(dict(ctx,commit="wrong"),pin),
                        (dict(ctx,task_key="other"),pin),(dict(ctx,thinking="on"),pin)]:
        with pytest.raises(ValueError):
            reload_store(root,meta,stamp,tmp_path/"independent/repo")
    with pytest.raises(ValueError):
        reload_store(root,ctx,pin,tmp_path/"foreign/independent/repo")


def test_elf_and_offset_boundaries():
    from optimization.hip_forge_envelope import static_failure, geometry_failure
    assert static_failure(resources(), [256,1,1],65536) is None
    assert static_failure(resources(group_segment_fixed_size=1), [256,1,1],65536) == "lds"
    for k in ("vgpr_spill_count","sgpr_spill_count"):
        assert static_failure(resources(**{k:1}),[64,1,1],0) == "spill"
    assert static_failure({},[64,1,1],0) == "unknown_elf"
    assert static_failure(resources(max_flat_workgroup_size=128),[256,1,1],0) == "block"
    assert geometry_failure(1<<29,1<<31,0,False) == "index_range"
    assert geometry_failure(1,4,8193,False) == "long_reduction"
    assert geometry_failure(1,4,8193,True) is None


def test_no_research_or_timing_selection():
    from optimization.hip_forge_envelope import dispatch, pack
    safe = build_safe_portfolio("silu_fp16_dev_v1")
    base = safe.variants["__default__"]
    rows = task_shapes(safe.task_key)
    from optimization.hip_multishape import classify_operator_shape
    rid = classify_operator_shape(safe.task_key,rows[0]["values"])["regime_id"]
    origin = replace(base, hip_source=base.hip_source+"\n// origin")
    candidate = replace(base,regime_id=rid,hip_source=base.hip_source+"\n// candidate")
    trial = replace(safe,variants={"__default__":origin,rid:candidate})
    ctx = dict(pci="test",task_hash=trial.task_hash,commit="test",task_key=trial.task_key)
    data = pack(trial,safe,ctx,"candidate","C0")
    calls = []
    def build(abi,variant,dims):
        calls.append(variant.source_sha256)
        return object(), {"resources":resources(vgpr_spill_count=int(len(calls)==1))}
    def check(kernel):
        return {"passed":len(calls)>2}
    def execute(**kw):
        return dispatch(data,digest(data),ctx,rows[0]["values"],build=build,check=check,**kw)
    kernel, log = execute()
    assert kernel and [s["reason"] for s in log] == ["spill","numeric_failure",None]
    assert log[-1]["path"] == "B"
    assert calls == [candidate.source_sha256,origin.source_sha256,base.source_sha256]
    stamp = digest(data)
    for changes in [dict(pci="other"),dict(commit="other")]:
        with pytest.raises(ValueError):
            dispatch(data,stamp,dict(ctx,**changes),rows[0]["values"],build=build,check=check)
    data["candidate"] = "other"
    with pytest.raises(ValueError):
        dispatch(data,stamp,ctx,rows[0]["values"],build=build,check=check)
    assert len(calls) == 3


def test_expansion_disjoint_and_routable():
    from optimization.hip_forge_envelope import extra_shapes
    from optimization.hip_multishape import classify_operator_shape
    for key in cohort()["tasks"]:
        old = task_shapes(key)
        rows = extra_shapes(key)
        assert 5 <= len(set(rows)) <= 8 and not set(rows).intersection(tuple(r["values"]) for r in old)
        assert any(d[-1]%8 for d in rows)
        assert all(classify_operator_shape(key,d)["regime_id"] for d in rows)


@pytest.mark.parametrize("key",list(cohort()["tasks"]))
def test_every_public_geometry_has_a_preflighted_fallback(key):
    from scripts.hip_forge_expand import seal
    from optimization.hip_forge_envelope import extra_shapes, dispatch, pack
    from runner.task_registry import get_task_adapter
    safe = build_safe_portfolio(key)
    task = get_task_adapter(key).task
    ctx = dict(pci="test",task_hash=safe.task_hash,commit="test",task_key=key)
    data = pack(safe,safe,ctx,"safety","B")
    for dims in extra_shapes(key):
        fn, trace = dispatch(data,digest(data),ctx,dims,
                             build=lambda *_:(object(),{"resources":resources()}),
                             check=lambda kernel:{"passed":True},
                             tensor_sizes=(100,400))
        assert fn is not None, trace
    for pattern in ("uniform","tail_probe","zeros"):
        inputs = task.reference.make_inputs(dict(zip(task.dimensions,extra_shapes(key)[0]),pattern=pattern,seed=2026))
        task.reference.validate_inputs(*inputs)
