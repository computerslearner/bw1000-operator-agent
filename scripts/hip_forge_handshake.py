"""One public task and one request, plus at most one JSON syntax repair. No device search."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from agent.hip_forge_generation import save
from agent.hip_forge_usage import COMPLETION_CAP
from agent.hip_forge_model import registered
from agent.hip_forge_protocol import ChargedGenerator
from agent.hip_forge_runtime import require
from agent.hip_skeleton_agent import OpenAICompatTransport
from optimization.shape_registry import task_shapes


def handshake(profile, task, thinking, out):
    shape = task_shapes(task)[0]["values"]
    out.mkdir(parents=True,exist_ok=False)
    model = OpenAICompatTransport(profile=profile,thinking=thinking,seed=0)
    start = time.monotonic()
    transport = ChargedGenerator(model, {"seconds":profile.timeout_s+150,"tokens":24576,"requests":2},start)
    schema = {"type":"object","properties":{"rank":{"type":"integer","enum":list(range(1,len(shape)+2))}},
              "required":["rank"],"additionalProperties":False}
    reply = transport.invoke(role="handshake", system_prompt="Return JSON with rank equal to the length of dimensions.",
                             user_payload={"dimensions":shape},schema=schema,receipt_dir=out/"request",
                             max_tokens=COMPLETION_CAP)
    paid = transport.accounting()
    ok = reply.parsed["rank"] == len(shape) and not paid["unknown_usage"]
    save(out/"handshake.json",dict(task=task,model=profile.model_id,format=profile.format,thinking=thinking,
                                  usage=paid,split_available=paid["reasoning_tokens"] is not None,
                                  seconds=time.monotonic()-start,passed=ok,
                                  formal_performance_eligible=False))
    require(ok,"incomplete adapter handshake")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",required=True)
    parser.add_argument("--thinking",choices=("on","off"),required=True)
    parser.add_argument("--task",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    handshake(registered(args.profile),args.task,args.thinking,args.out)
