import pytest

from agent.hip_forge_generation import save, digest
from agent.hip_forge_runtime import sha


def test_fixed_geometry_projection_uses_only_the_initial_subset():
    from agent.hip_forge_arms import fixed_profile
    data = dict(details=[{"shape":"a"},{"shape":"b"}],bottleneck_profile={"shapes":[{"us":4},{"us":7}]})
    view = fixed_profile(data,[{"shape_id":"b"}])
    assert view["bottleneck_profile"]["shapes"]==[{"us":7}]
    assert len(data["details"])==2
    with pytest.raises(ValueError):
        fixed_profile(data,[{"shape_id":"outside"}])


def test_mainline_cost_and_binding(tmp_path):
    from analysis.hip_forge_mainline import account
    path = tmp_path/"round-01"/"code-0"
    schema = dict(type="object",properties={},required=[])
    payload = dict(ticket="initial")
    req = dict(model="local",chat_template_kwargs=dict(enable_thinking=True),seed=3,max_completion_tokens=12288,
               response_format={"json_schema":{"schema":schema}},
               messages=[{"content":"system"},{"content":'{"ticket":"initial"}'}])
    save(path/"request.json",req)
    save(path/"response.json",dict(model="local",choices=[{"finish_reason":"stop"}],
         usage=dict(prompt_tokens=7,completion_tokens=40,completion_tokens_details=dict(reasoning_tokens=30))))
    ctx = dict(thinking="on",model="local",seed=3,arm="M")
    state = dict(prompt_tokens=7,completion_tokens=40,reasoning_tokens=30,content_tokens=10,role="coder",
                 model="local",thinking="on",finish_reason="stop",request_sha256=sha(path/"request.json"),
                 response_sha256=sha(path/"response.json"),max_completion_tokens=12288)
    save(path/"request-state.json",state)
    save(path/"call.json",dict(role="coder",payload=digest(payload),schema=digest(schema),prompt=digest("system")))
    cost = account(tmp_path,ctx,6)
    assert cost["charged_tokens"] == 10 and cost["tokens"] == 47 and cost["requests"] == 1
    for changed in (dict(arm="S"),dict(thinking="off"),dict(seed=4)):
        with pytest.raises(ValueError):
            account(tmp_path,dict(ctx,**changed),6)
    (path/"request.json").write_text("{}")
    with pytest.raises(ValueError):
        account(tmp_path,ctx,6)


def test_missing_and_assisted_never_enter_pure_pairs(tmp_path):
    from analysis.hip_forge_mainline import comparison, joined_panel
    records = joined_panel(tmp_path, "pending", 2, [("M","off"),("K","off")])
    assert [r["status"] for r in records] == ["missing","missing"]
    b = dict(anchor="x", origin="B", full_call_us={"a":1}, status="passed", pci="one")
    assert comparison(b,b) is None
    a = dict(b,origin="C0", initial="hash", task="t",index=0,commit="id")
    assert comparison(a,dict(a,status="budget_stop")) is None
    assert comparison(a,dict(a,pci="other")) is None
    assert comparison(a,dict(a,full_call_us={"a":2})) == 2


def test_replay_hides_observation_without_altering_grammar():
    from analysis.hip_forge_feedback_replay import mask_hardware
    data = dict(groups=[dict(group="g",i=0,events=["gap"],routes=["a","b"],recent=["winner"],
                bottleneck_profile={"shapes":[dict(dims=[1],measured={"us":1.0})]})],peers=["peer"])
    before = digest(data)
    masked = mask_hardware(data)
    assert digest(data)==before and masked["groups"][0]["routes"]==["a","b"]
    assert all(k not in str(masked) for k in ("measured","winner","gap","peer"))


def test_undo_is_a_fixed_launch_source_comparison():
    from analysis.hip_forge_mechanism import undo_candidates
    source = dict(promote=True,action="slot_patch",isa_delta={"row":dict(same_launch=True,same_text=False)})
    mixed = dict(source,action="custom_hip_patch",isa_delta={"row":dict(same_launch=False,same_text=False)})
    assert undo_candidates([mixed,dict(source,promote=False),dict(source,action="instantiate_skeleton")])==[]
    assert undo_candidates([source])==[source]
