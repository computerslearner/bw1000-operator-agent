import json
import pytest
from agent.hip_forge_model import ModelProfile, extract, FormatError


def test_profile_registry():
    from agent.hip_forge_model import registered
    assert registered("qwen-local").format == "strict_json_schema"
    for name in ("deepseek-chat","deepseek-reasoner"):
        profile = registered(name)
        req = profile.request("judge","system",{},SPEC,seed=9,temperature=.2,
                              max_tokens=12288,thinking="on")
        assert "seed" not in req and req["max_tokens"] == 12288
        assert ("temperature" in req) == (name=="deepseek-chat")

SPEC = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["read","write"]}},
        "required": ["choice"], "additionalProperties": False}


@pytest.mark.parametrize("style", ["strict_json_schema", "json_object", "prompt_json_extract"])
def test_protocol_only(style,monkeypatch):
    p=ModelProfile("https://api.example/v1","remote","EXAMPLE_TOKEN",style,(), "native")
    monkeypatch.setenv("EXAMPLE_TOKEN","never-print")
    payload=p.request("coder","system",{"contract":"abc"},SPEC,seed=9,temperature=.2,
                      max_tokens=12288,thinking="on")
    assert "seed" not in payload and "temperature" not in payload
    assert "never-print" not in json.dumps(payload)
    assert p.headers()["Authorization"] == "Bearer never-print"
    assert ("response_format" in payload) == (style!="prompt_json_extract")
    assert payload["messages"][1]["content"] == '{"contract": "abc"}'
    msg={"reasoning_content":"private","content":'<think>hidden</think>\n```json\n{"choice":"read"}\n```'}
    assert extract(msg,SPEC,strict=False)=={"choice":"read"}
    with pytest.raises(ValueError, match="enum"):
        extract({"content":'{"choice":"not-allowed"}'}, SPEC,strict=False)
    for invalid in ('{"choice":"read"} {"choice":"write"}', '<think>incomplete', 'bad'):
        with pytest.raises(FormatError):
            extract({"content":invalid},SPEC,strict=False)


def test_vllm_and_permissions_are_separate():
    q=ModelProfile("http://127.0.0.1:8003/v1","qwen")
    body=q.request("coder","system",{},SPEC,seed=0,temperature=.2,max_tokens=12288,thinking="on")
    assert body["temperature"]==.2 and body["seed"]==0
    assert body["chat_template_kwargs"]["enable_thinking"] and body["thinking_token_budget"]==4096
    assert body["response_format"]["json_schema"]["schema"]==SPEC
    with pytest.raises(TypeError):
        ModelProfile(**{**vars(q),"hint":"faster"})
    with pytest.raises(ValueError):
        ModelProfile("https://example.net?key=foo","model")


def test_handshake_one_task_no_key_saved(tmp_path,monkeypatch):
    import io
    from scripts.hip_forge_handshake import handshake
    from agent.hip_forge_model import registered
    monkeypatch.setenv("DEEPSEEK_API_KEY","never-print")
    def simulate(request,timeout):
        user=json.loads(request.data)["messages"][1]["content"]
        rank=len(json.loads(user)["dimensions"])
        payload={"choices":[{"finish_reason":"stop","message":{"content":json.dumps({"rank":rank})}}],
                 "usage":{"prompt_tokens":100,"completion_tokens":10}}
        return io.BytesIO(json.dumps(payload).encode())
    monkeypatch.setattr("urllib.request.urlopen",simulate)
    out=tmp_path/"probe"
    handshake(registered("deepseek-chat"),"rmsnorm_v1","off",out)
    receipt=json.loads((out/"handshake.json").read_text())
    assert receipt["passed"] and not receipt["split_available"] and receipt["usage"]["charged_tokens"]==10
    assert all("never-print" not in f.read_text() for f in out.rglob("*.json"))


def test_live_wrapper_counts_one_format_repair(tmp_path, monkeypatch):
    import io
    from agent.hip_forge_protocol import ChargedGenerator
    from agent.hip_skeleton_agent import OpenAICompatTransport

    p=ModelProfile("https://api.example/v1","remote","EXAMPLE_TOKEN","json_object",(),"native")
    monkeypatch.setenv("EXAMPLE_TOKEN","never-print")
    replies=iter(["bad",'<think>private</think>```json\n{"choice":"read"}\n```'])
    def post(request,timeout):
        assert request.get_header("Authorization") == "Bearer never-print"
        obj=dict(model="remote",choices=[dict(message=dict(content=next(replies)),finish_reason="stop")],
                 usage=dict(prompt_tokens=90,completion_tokens=20,completion_tokens_details=dict(reasoning_tokens=10)))
        return io.BytesIO(json.dumps(obj).encode())
    monkeypatch.setattr("urllib.request.urlopen",post)
    inner=OpenAICompatTransport(profile=p, thinking="on")
    gen=ChargedGenerator(inner,dict(tokens=96000,requests=5,seconds=600),0,clock=lambda:0)
    reply=gen.invoke(role="gen_coder",system_prompt="abc",user_payload={},schema=SPEC,
                     receipt_dir=tmp_path,max_tokens=12288)
    assert reply.parsed=={"choice":"read"}
    assert gen.accounting()["tokens"]==220 and gen.accounting()["requests"]==2
    for f in tmp_path.rglob("*.json"):
        assert "never-print" not in f.read_text() and "private" not in f.read_text()
