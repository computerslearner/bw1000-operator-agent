"""Interchangeable request, transport and text decoding for model services."""
import json
import os
import queue
import threading
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from agent import responses_api

MAX_REQUEST = 1024 * 1024
MAX_RESPONSE = 2 * 1024 * 1024


@dataclass(frozen=True)
class ModelReply:
    text: str
    usage: dict
    finish_reason: str
    model: str
    response_id: str | None = None


class ModelBackend(Protocol):
    def request(self, config, system, payload, schema): ...
    def dispatch(self, config, body, timeout): ...
    def decode(self, config, raw): ...


def token_usage(usage):
    result = {k: usage[k] for k in ("total_tokens","prompt_tokens","completion_tokens") if k in usage}
    details = usage.get("completion_tokens_details") or {}
    if "reasoning_tokens" in details:
        result["reasoning_tokens"] = details["reasoning_tokens"]
    if any(type(v) is not int or v < 0 for v in result.values()):
        raise ValueError("invalid model token usage")
    return result


class ChatCompletionsBackend:
    def request(self, config, system, payload, schema):
        body = {"model":config["name"], "messages":[{"role":"system","content":system},
                {"role":"user","content":json.dumps(payload,ensure_ascii=False,allow_nan=False)}],
                "max_tokens":config["max_tokens"], "temperature":config["temperature"], "stream":False,
                "chat_template_kwargs":{"enable_thinking":config.get("enable_thinking",False)}}
        if "thinking_token_budget" in config:
            budget=config["thinking_token_budget"]
            if type(budget) is not int or not 0 < budget < config["max_tokens"] or not config.get("enable_thinking"):
                raise ValueError("thinking budget requires enabled reasoning and room for the response")
            body["thinking_token_budget"]=budget
        if "source_output_tokens" in config:
            quota=config["source_output_tokens"]
            reasoning=config.get("thinking_token_budget",0) if config.get("enable_thinking") else 0
            if (type(quota) is not int or quota<1024 or config.get("generation_output") not in ("python_module","module_json","source_lines_json")
                    or config["max_tokens"]-reasoning<quota):
                raise ValueError("source output quota requires sufficient completion room outside reasoning")
        if "seed" in config:
            body["seed"]=config["seed"]
        control=config.get("generation_channel_control")
        if control is not None:
            policy=config.get("generation_policy")
            if (control not in ("guided_regex_v1","bounded_python_v1","bounded_python_v2","bounded_python_v3") or config.get("generation_output")!="python_module"
                    or policy not in ("complete_module_v3","contract_source_v6") or not config.get("enable_thinking")
                    or (schema is not None and policy!="contract_source_v6")
                    or (control in ("bounded_python_v1","bounded_python_v2","bounded_python_v3") and policy!="contract_source_v6")):
                raise ValueError("guided source control requires a thinking-on complete source policy")
            # Structured local edits retain their JSON schema. Only whole-source replies use this prefix.
            if schema is None:
                if control in ("bounded_python_v1","bounded_python_v2","bounded_python_v3"):
                    from agent.generation_source_channel import specification
                    body["structured_outputs"]={"regex":specification(config)["regex"]}
                else:
                    body["structured_outputs"]={"regex":"import torch"+chr(10)+r"[\s\S]*"}
        if schema is not None:
            if config.get("structured_output_transport") == "response_format_v1":
                body["response_format"]={"type":"json_schema","json_schema":{"name":"source_decision","schema":schema}}
            elif config.get("compact_vllm_json"):
                body["structured_outputs"]={"json":schema,"disable_any_whitespace":True}
            else:
                body["response_format"]={"type":"json_schema","json_schema":{"name":"source_decision","schema":schema}}
        return body

    def dispatch(self, config, body, timeout):
        headers={"Content-Type":"application/json"}
        if os.environ.get("HLK_MODEL_API_KEY"):
            headers["Authorization"]="Bearer "+os.environ["HLK_MODEL_API_KEY"]
        req=urllib.request.Request(config["base_url"].rstrip("/")+"/chat/completions",data=body,headers=headers)
        with urllib.request.urlopen(req,timeout=timeout) as response:
            return response.read(MAX_RESPONSE+1)

    def decode(self, config, raw):
        data=json.loads(raw)
        if data.get("model") != config["name"]:
            raise ValueError("model identity differs from configuration")
        choice=data["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError("truncated or incomplete model response")
        text=choice["message"].get("content")
        if not isinstance(text,str) or not text.strip():
            raise ValueError("model returned empty final text")
        return ModelReply(text,token_usage(data.get("usage") or {}),"stop",data["model"],data.get("id"))


class ResponsesBackend:
    def request(self, config, system, payload, schema):
        body=responses_api.request_data(config,system,payload,schema)
        if config.get("generation_output") == "python_module":
            body["text"]={"format":{"type":"text"}}
        return body

    def dispatch(self, config, body, timeout):
        return responses_api.dispatch(body,timeout)

    def decode(self, config, raw):
        data=json.loads(raw)
        if data.get("model") != config["name"]:
            raise ValueError("model identity differs from configuration")
        if data.get("status") != "completed":
            raise ValueError("incomplete Responses API result")
        parts=[p for m in data["output"] if m.get("type")=="message" for p in m["content"]]
        if not parts or any(p.get("type")!="output_text" for p in parts):
            raise ValueError("Responses API returned no complete text decision")
        return ModelReply("".join(p["text"] for p in parts),responses_api.usage(data),"stop",data["model"],data.get("id"))


_BACKENDS={"chat_completions":ChatCompletionsBackend(), "responses":ResponsesBackend()}


def register_backend(name, backend):
    if not isinstance(name,str) or not name or name in _BACKENDS:
        raise ValueError("invalid or duplicate model backend")
    if any(not callable(getattr(backend,k,None)) for k in ("request","dispatch","decode")):
        raise TypeError("model backend is missing a required operation")
    _BACKENDS[name]=backend


def get_backend(config):
    name=config.get("api","chat_completions")
    if name not in _BACKENDS:
        raise ValueError("unregistered model backend: "+str(name))
    if config.get("generation_channel_control") is not None and name!="chat_completions":
        raise ValueError("guided source control was verified only for chat_completions")
    return _BACKENDS[name]


def dispatch_before_deadline(backend, config, body, seconds):
    if seconds <= 0:
        raise TimeoutError("model wall budget exhausted before dispatch")
    result=queue.Queue(maxsize=1)
    def invoke():
        try:
            result.put((True,backend.dispatch(config,body,seconds)))
        except Exception as error:
            result.put((False,error))
    threading.Thread(target=invoke,daemon=True).start()
    try:
        passed,value=result.get(timeout=seconds)
    except queue.Empty:
        raise TimeoutError("model request deadline exceeded; dispatch outcome unknown") from None
    if not passed:
        raise value
    return value
