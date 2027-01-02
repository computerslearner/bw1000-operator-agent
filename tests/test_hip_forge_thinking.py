import io
import json
from unittest.mock import patch

import pytest

from agent.hip_forge_protocol import ChargedGenerator, within_budget
from agent.hip_skeleton_agent import OpenAICompatTransport
from agent.hip_forge_schedule import Ledger, Limits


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
                   receipt_dir=tmp_path, max_tokens=12288)
    payload=json.loads((tmp_path/"request.json").read_text())
    assert payload["chat_template_kwargs"]["enable_thinking"] == (mode=="on")
    assert payload["max_completion_tokens"] >= 12288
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
