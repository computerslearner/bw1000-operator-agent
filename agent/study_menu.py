"""The menu arm sees legal mappings but cannot change the source body."""
from agent.generation import read
from agent.scoped_proposal import Advisor,CONFIG,SCHEDULE,service,receipt


def choose(work,payload):
    keys=list(payload["available"])
    props=dict(hypothesis=dict(type="string"),launch=dict(type="string",enum=keys))
    schema=dict(type="object",properties=props,required=list(props),additionalProperties=False)
    advisor=Advisor(dict(read(CONFIG)["model"],max_tokens=720,thinking_token_budget=192,
                    compact_vllm_json=True),system=SCHEDULE,response_schema=schema)
    req=work/"request.json"
    if req.exists():
        state=read(work/"request-state.json")
        if (state["status"] not in ("parsed","invalid_response") or read(req)!=advisor.request_data(payload)
                or any(receipt(work/(k+".json"))["sha256"]!=state[k+"_sha256"] for k in ("request","response"))):
            raise RuntimeError("changed or unresolved menu dispatch")
        reply=advisor.parse_response((work/"response.json").read_bytes(),req.stat().st_size)[0]
    else:
        with service(CONFIG,str(work)):
            reply=advisor.propose(payload,work,600)[0]
    if not isinstance(reply,dict) or set(reply)!=set(props) or reply["launch"] not in keys:
        raise ValueError("invalid menu choice")
    return reply|{"body":""}
