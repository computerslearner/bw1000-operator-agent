import io
import json
from unittest.mock import patch

import pytest

from agent.hip_forge_protocol import ChargedGenerator, within_budget
from agent.hip_skeleton_agent import OpenAICompatTransport
from agent.hip_forge_schedule import Ledger, Limits


@pytest.mark.parametrize("profile,field", [
    ("qwen-local", "thinking_token_budget"), ("qwen4-max", "thinking_budget"),
    ("deepseek-v4-pro", "thinking_budget")])
def test_selective_origin_leaves_a_real_repair_and_does_not_shrink_body(tmp_path,monkeypatch,profile,field):
    from agent.hip_forge_model import registered
    from agent.hip_forge_schedule import StopBudget
    from analysis.hip_forge_mainline import account
    from agent.hip_forge_generation import digest
    monkeypatch.setenv("DASHSCOPE_API_KEY","offline-placeholder")
    now = [0.]
    spec=registered(profile)
    transport = OpenAICompatTransport(thinking="selective",profile=spec,seed=1,temperature=0.2)
    gen = ChargedGenerator(transport,dict(seconds=720,requests=5,tokens=96000),0,clock=lambda:now[0])
    def send(role):
        raw = dict(model=spec.model_id,usage=dict(prompt_tokens=11,completion_tokens=8,reasoning_tokens=5),
                   choices=[dict(finish_reason="stop",message=dict(content="{}"))])
        folder=tmp_path/"chain-0"/("proposal-0" if role=="gen_coder" else "proposal-1")
        with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(raw).encode())):
            gen.invoke(role=role,system_prompt="request",user_payload={},schema={"type":"object"},
                       receipt_dir=folder,max_tokens=16384)
        return json.loads((folder/"request.json").read_text())
    primary=send("gen_coder")
    assert 2048 <= primary[field] < 8192
    now[0]=390
    repair=send("gen_debugger")
    assert 512 <= repair[field] < primary[field]
    assert repair[spec.token_field]==primary[spec.token_field]==16384
    assert len({"thinking_budget","thinking_token_budget"} & repair.keys())==1
    ctx=dict(model_profile=profile,profile_hash=digest(vars(spec)),model=spec.model_id,seed=1,thinking="selective")
    assert account(tmp_path,ctx,10)==gen.accounting()
    assert repair.get("chat_template_kwargs",repair)["enable_thinking"]
    now[0]=554
    with pytest.raises(StopBudget):
        send("gen_debugger")
    assert gen.requests==2 and not gen.unknown


@pytest.mark.parametrize("role,action,active",[
    ("judge",None,False),("fixed_judge",None,False),("gen_coder",None,True),
    ("gen_debugger",None,True),("coder","instantiate_skeleton",False),
    ("debugger","instantiate_skeleton",False),("coder","custom_hip_patch",True),
    ("single_agent",None,False),("single_agent","slot_patch",True),("format","slot_patch",False)])
def test_selective_is_per_request_and_not_per_model(tmp_path,role,action,active):
    from agent.hip_forge_model import registered
    spec = {"properties":{"action":{"enum":[action]}}} if action else {}
    for label,profile in (("default",None),("profile",registered("qwen-local"))):
        path = tmp_path/label
        model = OpenAICompatTransport(thinking="selective",profile=profile)
        raw = dict(usage=dict(prompt_tokens=1,completion_tokens=2,reasoning_tokens=int(active)),
                   choices=[dict(finish_reason="stop",message=dict(content="{}"))])
        with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(raw).encode())):
            model.invoke(role=role,system_prompt="request",user_payload={},schema=spec,
                         receipt_dir=path,max_tokens=16384)
        payload=json.loads((path/"request.json").read_text())
        assert payload["chat_template_kwargs"]["enable_thinking"] == active
        state=json.loads((path/"request-state.json").read_text())
        assert state["thinking"] == ("on" if active else "off")
        assert state["thinking_policy"] == "selective"
        assert ("thinking_token_budget" in payload) == active
        if active:
            assert payload["thinking_token_budget"] == 8192
            assert payload["max_completion_tokens"] == state["max_completion_tokens"] == 16384


@pytest.mark.parametrize("stage,active",[("gate1_compile","on"),("gate2_numeric","on"),
                                         ("gate0","off"),("precheck_duplicate_knobs","off")])
def test_debugger_uses_failure_stage(stage,active):
    from agent.hip_forge_usage import request_thinking
    spec={"properties":{"action":{"enum":["instantiate_skeleton"]}}}
    payload={"current_failure":{"stage":stage}}
    for role in ("debugger","single_agent"):
        assert request_thinking("selective",role,spec,payload)==active
        for forced in ("on","off"):
            assert request_thinking(forced,role,spec,payload)==forced


@pytest.mark.parametrize("mode,reason", [("on", 80), ("off", 0), ("on", None)])
def test_thinking_transport_and_charges(tmp_path, mode, reason):
    usage = dict(prompt_tokens=250, completion_tokens=100,
                 completion_tokens_details={"reasoning_tokens":reason})
    raw = dict(usage=usage, choices=[dict(finish_reason="stop",message=dict(
        content='{"ok":true}', reasoning="private", reasoning_content="private"))])
    model = OpenAICompatTransport(thinking=mode, max_retries=0)
    limits = dict(seconds=600, tokens=96000, requests=5)
    gen = ChargedGenerator(model, limits, 0, clock=lambda:0)
    with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(raw).encode())):
        gen.invoke(role="gen_coder", system_prompt="code", user_payload={}, schema={},
                   receipt_dir=tmp_path, max_tokens=16384)
    payload=json.loads((tmp_path/"request.json").read_text())
    assert payload["chat_template_kwargs"]["enable_thinking"] == (mode=="on")
    assert payload["max_completion_tokens"] == 16384
    assert "private" not in (tmp_path/"response.json").read_text()
    state=json.loads((tmp_path/"request-state.json").read_text())
    ledger=Ledger(Limits(4, 8, 200, 600, 120, 90, 100, 100),thinking=mode)
    ledger.charge(state)
    for data in (ledger.snapshot(),gen.accounting()):
        assert data["tokens"] == 350
        assert data["prompt_tokens"] == 250
        assert data["reasoning_tokens"] == reason
        assert data["content_tokens"] == (100-reason if reason is not None else None)
        assert data["charged_tokens"] == (100-(reason or 0))
        assert within_budget(dict(seconds=600,tokens=100),data,10)
    ledger.ensure(tokens=100)


@pytest.mark.parametrize("n", [4,10,18])
def test_build_and_final_reserve_matches_actual_shape_count(n):
    from agent.hip_forge_schedule import StopBudget
    limits=Limits(3,10,50000,600,60,30,2000,n*2)
    ledger=Ledger(limits,shape_count=n)
    ledger.build()
    assert ledger.builds == n
    with pytest.raises(StopBudget):
        ledger.ensure(builds=1)
    ledger.build(final=True)
    assert ledger.builds == 2*n


def test_unregistered_shape_population_budget():
    from agent.hip_forge_protocol import cohort, allowances
    cfg=cohort()
    limits=allowances(cfg,"development_contract",groups={"generic":list(range(17))})
    assert limits["groups"]==1 and limits["search"]["rounds"]==6
    assert limits["search"]["builds"] >= 17*5*2


@pytest.mark.parametrize("n",[2,3,4,5,6])
def test_mainline_c0_reserve_is_funded_by_search_even_for_the_off_arm(n):
    from agent.hip_forge_protocol import allowances,cohort
    cfg=cohort()
    groups={str(i):[i] for i in range(n)}
    old=allowances(cfg,"public",groups=groups)
    new=allowances(cfg,"public",groups=groups,mainline=True)
    assert new["generation"]["seconds"]-120 >= 600
    assert new["search"]["seconds"] > new["search"]["challenge_seconds"] + new["search"]["final_seconds"]
    for k in ("seconds","tokens","requests"):
        assert sum(new[x][k] for x in ("search","generation"))==sum(old[x][k] for x in ("search","generation"))
    for k in ("rounds","shape_windows","builds"):
        assert new["search"][k]==old["search"][k]
