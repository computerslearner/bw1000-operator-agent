import json
import pytest
from agent.hip_forge_model import ModelProfile, extract, FormatError


def test_profile_registry():
    from agent.hip_forge_model import registered
    assert registered("qwen-local").format == "strict_json_schema"
    for name in ("deepseek-chat","deepseek-reasoner"):
        profile = registered(name)
        req = profile.request("judge","system",{},SPEC,seed=9,temperature=.2,
                              max_tokens=65536,thinking="on")
        assert "seed" not in req and req["max_tokens"] == 16384
        assert ("temperature" in req) == (name=="deepseek-chat")


@pytest.mark.parametrize("name", ["qwen4-max", "deepseek-v4-pro", "qwen3.8-27b"])
def test_dashscope_wire(name, tmp_path, monkeypatch):
    import io
    from agent.hip_forge_model import registered
    from agent.hip_skeleton_agent import OpenAICompatTransport
    from agent.hip_forge_protocol import ChargedGenerator
    profile = registered(name)
    endpoint = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert profile.base_url == endpoint and profile.model_id == name
    assert profile.api_key_env == "DASHSCOPE_API_KEY" and profile.thinking_channel == "dashscope"
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(KeyError):
        profile.headers()
    monkeypatch.setenv("DASHSCOPE_API_KEY", "offline-placeholder")
    def body(mode, limit):
        return profile.request("coder", "system", {}, SPEC, seed=9, temperature=.2,
                               max_tokens=limit, thinking=mode)
    short = body("on", 4095)
    assert short["thinking_budget"] == 2047 and short["enable_thinking"] is True
    assert body("on", 65536)["max_tokens"] == 16384
    assert body("on", 16384)["thinking_budget"] == 8192
    off = body("off", 4096)
    assert off["enable_thinking"] is False and "thinking_budget" not in off
    def post(request, timeout):
        payload = json.loads(request.data)
        assert request.full_url == endpoint + "/chat/completions"
        assert request.get_header("Authorization") == "Bearer offline-placeholder"
        from agent.hip_forge_usage import generation_reserve
        assert payload["enable_thinking"] and payload["max_tokens"] == 16384
        assert payload["thinking_budget"] == generation_reserve(900,0,True)["reasoning_cap"]
        assert not {"chat_template_kwargs", "thinking_token_budget", "thinking"} & payload.keys()
        fmt = payload["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
        assert fmt["json_schema"]["schema"] == SPEC
        msg = dict(content='{"choice":"write"}', reasoning_content="private-trace")
        usage = dict(prompt_tokens=20, completion_tokens=105, completion_tokens_details=dict(reasoning_tokens=98))
        return io.BytesIO(json.dumps(dict(choices=[dict(message=msg, finish_reason="stop")], usage=usage)).encode())
    monkeypatch.setattr("urllib.request.urlopen", post)
    transport = OpenAICompatTransport(profile=profile, thinking="selective")
    gen = ChargedGenerator(transport, dict(tokens=96000, requests=5, seconds=900), 0, clock=lambda:0)
    result = gen.invoke(role="gen_coder", system_prompt="test", user_payload={}, schema=SPEC,
                        receipt_dir=tmp_path, max_tokens=16384)
    assert result.parsed == {"choice":"write"}
    cost = gen.accounting()
    assert [cost[k+"_tokens"] for k in ("prompt","content","reasoning")] == [20,7,98]
    for f in tmp_path.rglob("*.json"):
        assert "offline-placeholder" not in f.read_text() and "private-trace" not in f.read_text()


def test_native_reasoner_accounting_and_output_cap(tmp_path,monkeypatch):
    import io
    from agent.hip_forge_model import registered
    from agent.hip_skeleton_agent import OpenAICompatTransport
    from agent.hip_forge_protocol import ChargedGenerator
    monkeypatch.setenv("DEEPSEEK_API_KEY","dummy-secret")
    def post(request,timeout):
        payload=json.loads(request.data)
        assert payload["max_tokens"]==16384 and "thinking_token_budget" not in payload
        reply=dict(content='<think>private</think>{"choice":"write"}', reasoning_content="private")
        usage=dict(prompt_tokens=36,completion_tokens=8202,completion_tokens_details=dict(reasoning_tokens=8192))
        return io.BytesIO(json.dumps(dict(usage=usage,choices=[dict(message=reply,finish_reason="stop")])).encode())
    monkeypatch.setattr("urllib.request.urlopen",post)
    transport=OpenAICompatTransport(profile=registered("deepseek-reasoner"),thinking="selective")
    gen=ChargedGenerator(transport,dict(tokens=96000,requests=5,seconds=900),0,clock=lambda:0)
    result=gen.invoke(role="gen_coder",system_prompt="test",user_payload={},schema=SPEC,
                      receipt_dir=tmp_path,max_tokens=16384)
    assert result.parsed=={"choice":"write"}
    cost=gen.accounting()
    assert (cost["tokens"],cost["prompt_tokens"],cost["reasoning_tokens"],cost["content_tokens"])==(8238,36,8192,10)
    for f in tmp_path.glob("*.json"):
        assert "private" not in f.read_text() and "dummy-secret" not in f.read_text()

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
    body=q.request("coder","system",{},SPEC,seed=0,temperature=.2,max_tokens=16384,thinking="on")
    assert body["temperature"]==.2 and body["seed"]==0
    assert body["chat_template_kwargs"]["enable_thinking"] and body["thinking_token_budget"]==8192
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
        assert json.loads(request.data)["max_completion_tokens"]==16384
        obj=dict(model="remote",choices=[dict(message=dict(content=next(replies)),finish_reason="stop")],
                 usage=dict(prompt_tokens=90,completion_tokens=20,completion_tokens_details=dict(reasoning_tokens=10)))
        return io.BytesIO(json.dumps(obj).encode())
    monkeypatch.setattr("urllib.request.urlopen",post)
    inner=OpenAICompatTransport(profile=p, thinking="on")
    gen=ChargedGenerator(inner,dict(tokens=96000,requests=5,seconds=600),0,clock=lambda:0)
    reply=gen.invoke(role="gen_coder",system_prompt="abc",user_payload={},schema=SPEC,
                     receipt_dir=tmp_path,max_tokens=16384)
    assert reply.parsed=={"choice":"read"}
    assert gen.accounting()["tokens"]==220 and gen.accounting()["requests"]==2
    for f in tmp_path.rglob("*.json"):
        assert "never-print" not in f.read_text() and "private" not in f.read_text()
