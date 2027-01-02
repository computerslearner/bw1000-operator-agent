"""Provider capabilities for the common HIP-Forge wire protocol."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit
from agent.hip_forge_usage import COMPLETION_CAP, REASONING_CAP


class FormatError(ValueError):
    """Malformed JSON. Never use format repair to substitute an action."""


def registered(name):
    config = Path(__file__).resolve().parents[1] / "configs/hip_forge_models.json"
    return ModelProfile(**json.loads(config.read_bytes())[name])


@dataclass(frozen=True)
class ModelProfile:
    base_url: str
    model_id: str
    api_key_env: str | None = None
    format: str = "strict_json_schema"
    sampling: tuple[str, ...] = ("temperature","seed")
    thinking_channel: str = "vllm"
    token_field: str = "max_completion_tokens"
    completion_cap: int = COMPLETION_CAP
    timeout_s: int = 900
    retries: int = 0

    def __post_init__(self):
        endpoint = urlsplit(self.base_url)
        if (endpoint.scheme not in ("http","https") or not endpoint.hostname or endpoint.username
                or endpoint.password or endpoint.query or endpoint.fragment):
            raise ValueError("use a credential-free endpoint")
        if self.format not in ("strict_json_schema","json_object","prompt_json_extract"):
            raise ValueError("unknown JSON protocol")
        if self.thinking_channel not in ("vllm","native","deepseek","dashscope"):
            raise ValueError("unknown thinking protocol")
        if self.thinking_channel == "dashscope" and self.api_key_env != "DASHSCOPE_API_KEY":
            raise ValueError("DashScope requires DASHSCOPE_API_KEY")
        if set(self.sampling)-{"seed","temperature"} or self.token_field not in ("max_tokens","max_completion_tokens"):
            raise ValueError("invalid provider parameters")
        if self.timeout_s <= 0 or self.retries < 0 or not 0 < self.completion_cap <= COMPLETION_CAP:
            raise ValueError("invalid request bounds")

    def headers(self):
        headers={"Content-Type":"application/json"}
        if self.api_key_env:
            headers["Authorization"]="Bearer "+os.environ[self.api_key_env]
        return headers

    def request(self,role,system,payload,schema,*,seed,temperature,max_tokens,thinking):
        body={"model":self.model_id,self.token_field:min(self.completion_cap,max_tokens)}
        if thinking not in ("on","off"):
            raise ValueError("explicit mode required")
        for k,v in (("temperature",temperature),("seed",seed)):
            if k in self.sampling and v is not None:
                body[k]=v
        if self.thinking_channel=="vllm":
            body["chat_template_kwargs"]={"enable_thinking":thinking=="on"}
            if thinking=="on":
                body["thinking_token_budget"]=min(REASONING_CAP,body[self.token_field]//2)
        elif self.thinking_channel=="dashscope":
            body["enable_thinking"] = thinking == "on"
            if body["enable_thinking"]:
                body["thinking_budget"] = min(REASONING_CAP, body[self.token_field] // 2)
        elif self.thinking_channel=="deepseek":
            body["thinking"]={"type":"enabled" if thinking=="on" else "disabled"}
        if self.format=="strict_json_schema":
            body["response_format"]={"type":"json_schema","json_schema":{
                "name":"hip_skeleton_"+role,"strict":True,"schema":dict(schema)}}
        else:
            if self.format=="json_object":
                body["response_format"]={"type":"json_object"}
            system+="\nReturn one JSON object following this schema:\n"+json.dumps(schema,sort_keys=True)
        body["messages"]=[dict(role="system",content=system),
                          dict(role="user",content=json.dumps(payload,ensure_ascii=False,sort_keys=True))]
        return body


def strip_reasoning(content):
    content=re.sub(r"^\s*<think>.*?</think>\s*","",content or "",flags=re.S)
    if content.lstrip().startswith("<think>"):
        raise FormatError("unterminated reasoning block")
    return content.strip()


def check_schema(value,schema):
    if set(schema)=={"anyOf"}:
        for branch in schema["anyOf"]:
            try:
                return check_schema(value,branch)
            except ValueError:
                continue
        raise ValueError("not a legal enum combination")
    types={"object":(dict,), "string":(str,), "integer":(int,), "array":(list,),
           "boolean":(bool,), "number":(float,int),"null":(type(None),)}
    if "type" in schema and type(value) not in types[schema["type"]]:
        raise ValueError("wrong field type")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("not a legal enum")
    if isinstance(value,dict):
        props=schema.get("properties",{})
        if set(schema.get("required",()))-value.keys() or (
                not schema.get("additionalProperties",True) and value.keys()-props.keys()):
            raise ValueError("missing or extra fields")
        for k in value.keys() & props.keys():
            check_schema(value[k],props[k])
    if isinstance(value,list):
        for v in value:
            check_schema(v,schema.get("items",{}))
    return value


def extract(message,schema,*,strict):
    body=strip_reasoning(message.get("content"))
    if not strict:
        begin,end=body.find("{"),body.rfind("}")
        if begin>=0 and end>begin:
            body=body[begin:end+1]
    try:
        data=json.loads(body)
    except json.JSONDecodeError as exc:
        raise FormatError("invalid JSON") from exc
    return check_schema(data,schema)


def correction(folder):
    """One syntax-only repair. The caller must reserve and charge it like any other request."""
    response = json.loads((folder/"response.json").read_bytes())
    content = response["choices"][0]["message"]["content"]
    if not content:
        raise FormatError("no content for format correction")
    return {"role":"format", "receipt_dir":folder/"format", "max_tokens":min(12288,len(content.encode())+512),
            "system_prompt":"Repair JSON syntax only. Preserve all choices, numbers and source. Output JSON.",
            "user_payload":{"malformed":content}}
