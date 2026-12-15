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
