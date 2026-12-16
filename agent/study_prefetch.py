"""Prepare only the model side of pending study starts while scoring devices are occupied."""
import argparse
from pathlib import Path

from agent import generation
from agent.generation import read
from agent.source_scoring import bound
from agent.v2_suite import service


def run(out):
    spec=read(out/"plan.json")
    for ref in spec["code"]+[spec["model"],spec["release"]]:
        bound(ref)
    for item in spec["starts"]:
        run=item["run"]
        config=bound(item["config"])
        file=generation.RUNS/run/"generation.json"
        if file.exists():
            state=read(file)
            if (state["status"]=="failed" and state["stage"]=="generate"
                    and state["model_calls"]<spec["budget"]["generation"]
                    and (bound(state["config"])==config and state["id"]==run)):
                with service(config,run):
                    if state!=read(file):
                        continue
                    try:
                        generation.repair(run,budget=spec["budget"]["generation"],defer_device=True)
                    except ValueError:
                        if read(file)["status"]!="failed":
                            raise
                    result=read(file)
                    if result["model_calls"]!=state["model_calls"]+1:
                        raise ValueError("repair budget mismatch")
                    print(item["key"],item["index"],result["status"],flush=True)
            continue
        with service(config,run):
            if file.exists():
                continue
            generation.prepare(item["task"],run_id=run,config_path=config)
            try:
                generation.resume(run,defer_device=True)
            except ValueError:
                state=read(file)
                if state["status"]!="failed" or state["model_calls"]!=1:
                    raise
        state=read(file)
        if state["model_calls"]!=1 or state["task"]!=item["task"]:
            raise ValueError("unexpected generation identity")
        print(item["key"],item["index"],state["status"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    run(cli.parse_args().out.resolve())
