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
    other=root.with_name("key-d0-M-selective")
    main=dict(ctx,arm="M",thinking="selective",p0="C0")
    save(other/"result.json",dict(context=main))
    assert reload_store(other,main,sha(other/"result.json"),tmp_path/"independent/repo").directory==store.directory
    with pytest.raises(ValueError):
        reload_store(other,dict(main,arm="K"),sha(other/"result.json"),tmp_path/"independent/repo")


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


@pytest.mark.parametrize("failure", ["vgpr_spill_count", "sgpr_spill_count"])
def test_sealed_parallel_before_origin_only_after_route_spill(failure):
    from optimization.hip_forge_envelope import dispatch, pack
    from optimization.hip_multishape import classify_operator_shape
    safe = build_safe_portfolio("matmul_v1")
    base = safe.variants["__default__"]
    dims = task_shapes(safe.task_key)[0]["values"]
    rid = classify_operator_shape(safe.task_key,dims)["regime_id"]
    origin = replace(base,hip_source=base.hip_source+"\n// origin")
    route = replace(base,regime_id=rid,hip_source=base.hip_source+"\n// route")
    trial = replace(safe,variants={"__default__":origin,rid:route})
    ctx = dict(task_key=safe.task_key,task_hash=safe.task_hash,pci="test",arm="M")
    data = pack(trial,safe,ctx,"id","C0")
    stamp = digest(data)
    def run(first, parallel=None):
        checked = []
        def build(abi,v,shape):
            info = first if v==route else resources()
            if v.primitive_id=="parallel_cyclic_order" and parallel=="spill":
                info = resources(**{failure:1})
            return v, {"resources":info}
        def check(v):
            checked.append(v.primitive_id)
            return dict(passed=not (v.primitive_id=="parallel_cyclic_order" and parallel=="wrong"))
        kernel, trace = dispatch(data,stamp,ctx,dims,build=build,check=check)
        assert digest(data)==stamp
        return kernel,[(r["path"],r["reason"]) for r in trace],checked
    spill = resources(**{failure:1})
    kernel, trace, checked = run(spill)
    assert kernel.source_sha256 == data["parallel_recovery"]["source_sha256"]
    assert trace == [("route","spill"),("parallel_recovery",None)]
    assert checked == ["parallel_cyclic_order"]
    for case,reason in [("spill","spill"),("wrong","numeric_failure")]:
        kernel, trace, checked = run(spill,case)
        assert kernel==origin and trace==[("route","spill"),("parallel_recovery",reason),("C0",None)]
        assert len(checked)==(1 if case=="spill" else 2)
    assert run({})[1]==[("route","unknown_elf"),("C0",None)]
    assert run(resources())[1]==[("route",None)]


def test_expansion_disjoint_and_routable():
    from optimization.hip_forge_envelope import extra_shapes
    from optimization.hip_multishape import classify_operator_shape
    for key in cohort()["tasks"]:
        old = task_shapes(key)
        rows = extra_shapes(key)
        assert 5 <= len(set(rows)) <= 8 and not set(rows).intersection(tuple(r["values"]) for r in old)
        assert any(d[-1]%8 for d in rows)
        assert all(classify_operator_shape(key,d)["regime_id"] for d in rows)


def test_numeric_recovery_requires_failed_b_and_does_not_touch_serial_origin():
    from optimization.hip_forge_envelope import dispatch, pack
    safe = build_safe_portfolio("matmul_bias_silu_v1")
    ctx=dict(task_key=safe.task_key,task_hash=safe.task_hash,pci="test")
    data=pack(safe,safe,ctx,"id","B")
    assert "warpSize" in data["numeric_recovery"]["hip_source"]
    def run(ok):
        return dispatch(data,digest(data),ctx,task_shapes(safe.task_key)[0]["values"],
                        build=lambda abi,v,d:(v,{"resources":resources()}),
                        check=lambda v:dict(passed=ok or v.primitive_id=="cyclic_order"))
    assert [r["path"] for r in run(True)[1]]==["B"]
    assert [r["reason"] for r in run(False)[1]]==["numeric_failure",None]
    assert run(False)[0].primitive_id=="cyclic_order"


@pytest.mark.parametrize("key", ["matmul_v1","matmul_bias_silu_v1"])
def test_parallel_recovery_keeps_stage_order_and_terminal_serial_fallback(key):
    from optimization.hip_forge_envelope import dispatch, pack
    safe=build_safe_portfolio(key)
    ctx=dict(task_key=key,task_hash=safe.task_hash,pci="test",arm="M")
    data=pack(safe,safe,ctx,"id","B")
    tiled=data["parallel_recovery"]
    assert "hlk_mmac_f32_16x16x8_f32" in tiled["hip_source"]
    assert "warpSize" in tiled["hip_source"]
    def run(accept):
        return dispatch(data,digest(data),ctx,task_shapes(key)[0]["values"],
                        build=lambda abi,v,d:(v,{"resources":resources()}),
                        check=lambda v:dict(passed=v.primitive_id==accept))
    assert [a["path"] for a in run(tiled["primitive_id"])[1]]==["B","parallel_recovery"]
    assert [a["path"] for a in run("cyclic_order")[1]]==["B","parallel_recovery","numeric_recovery"]
    assert pack(safe,safe,dict(ctx,arm="K"),"id","B").get("parallel_recovery") is None
    tiled["launch_spec"]["block"][0]=128
    with pytest.raises(ValueError):
        run("cyclic_order")


@pytest.mark.parametrize("key",["softmax_v1","reduce_sum_v1"])
def test_reviewed_stream_is_sealed_and_not_a_label(key):
    from optimization.hip_forge_envelope import dispatch, pack
    safe = build_safe_portfolio(key)
    ctx=dict(task_key=key,task_hash=safe.task_hash,pci="test")
    data=pack(safe,safe,ctx,"id","B")
    stream=data["variants"]["__stream__"]
    assert stream["source_sha256"]!=data["safety"]["source_sha256"]
    def run():
        return dispatch(data,digest(data),ctx,(64,16384),tensor_sizes=(1048576,2097152),
                        build=lambda abi,v,d:(v,{"resources":resources()}),check=lambda v:dict(passed=True))
    assert run()[1][-1]["path"]=="stream"
    data["variants"]["__stream__"]=data["safety"]
    with pytest.raises(ValueError):
        run()


def test_generalization_floor_separates_near_miss_unknown_and_disaster():
    from optimization.hip_forge_envelope import generalization
    v=generalization([1.5,1,.5,.95],4)
    assert v["safe"] and v["fast_1"]==.5 and v["fast_1_5"]==.25
    for speeds in [[1,None],[1,.4999],[1,float("nan")],[1]]:
        assert not generalization(speeds,2)["safe"]


@pytest.mark.parametrize("key",["softmax_v1","matmul_bias_silu_v1"])
def test_evaluator_does_not_add_source_to_knob_only_or_fixed_plans(key):
    from optimization.hip_forge_envelope import pack
    safe=build_safe_portfolio(key)
    for arm in ("K","F"):
        data=pack(safe,safe,dict(task_key=key,task_hash=safe.task_hash,arm=arm),"id","B")
        assert "__stream__" not in data["variants"] and data["numeric_recovery"] is None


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
