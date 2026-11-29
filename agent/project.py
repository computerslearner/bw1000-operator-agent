"""One durable project entry point connecting trusted engineering stages."""
import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from agent.source_scoring import bound, receipt
from optimization.jobs import device_slot
from optimization.search_protocol import canonical
from runner.contract import ROOT
from runner.observation import digest
from runner.process import save


@dataclass(frozen=True)
class Handler:
    execute: object
    required: set
    optional: set


class StageFailed(RuntimeError):
    pass


HANDLERS={}


def register(kind, required, optional=()):
    def decorator(function):
        if kind in HANDLERS:raise ValueError("duplicate project handler")
        HANDLERS[kind]=Handler(function,set(required),set(optional))
        return function
    return decorator


def load_handlers():
    from agent import workflow_steps


def references(value):
    if isinstance(value,dict):
        if set(value)=={"stage","output"}:yield value["stage"]
        else:
            for item in value.values():yield from references(item)
    elif isinstance(value,list):
        for item in value:yield from references(item)


def ordered(config):
    if not isinstance(config,dict) or set(config)!={"schema_version","name","stages"} or config["schema_version"]!=1:
        raise ValueError("invalid project schema")
    if not isinstance(config["name"],str) or not config["name"] or not isinstance(config["stages"],list):
        raise ValueError("invalid project name or stages")
    lookup={}
    for stage in config["stages"]:
        if not isinstance(stage,dict) or set(stage)!={"id","kind","needs","inputs"}:
            raise ValueError("invalid stage fields")
        key=stage["id"]
        if not isinstance(key,str) or not re.fullmatch("[a-z][a-z0-9_-]{0,63}",key) or key in lookup:
            raise ValueError("invalid or duplicate stage ID")
        handler=HANDLERS.get(stage["kind"])
        if handler is None:raise ValueError("unknown stage kind")
        inputs=stage["inputs"]
        if not isinstance(inputs,dict) or not handler.required<=inputs.keys() or inputs.keys()-handler.required-handler.optional:
            raise ValueError("missing or unknown stage input")
        needs=stage["needs"]
        if not isinstance(needs,list) or any(not isinstance(x,str) for x in needs) or len(set(needs))!=len(needs):
            raise ValueError("invalid dependencies")
        if set(references(inputs))-set(needs):raise ValueError("artifact reference is not declared as a dependency")
        lookup[key]=stage
    if any(n not in lookup for s in lookup.values() for n in s["needs"]):raise ValueError("unknown dependency")
    result=[];done=set()
    while len(done)<len(lookup):
        ready=[s for k,s in lookup.items() if k not in done and set(s["needs"])<=done]
        if not ready:raise ValueError("project contains a dependency cycle")
        result.extend(ready);done.update(s["id"] for s in ready)
    return result


def resolve(value, outputs):
    if isinstance(value,dict):
        if set(value)=={"stage","output"}:
            return outputs[value["stage"]][value["output"]]
        if set(value)=={"path","sha256"}:bound(value)
        return {k:resolve(v,outputs) for k,v in value.items()}
    if isinstance(value,list):return [resolve(v,outputs) for v in value]
    return value


def code_fingerprint():
    files=[p for name in ("agent","optimization","analysis","runner") for p in (ROOT/name).glob("*.py")]
    files+=[ROOT/"tasks/task_catalog.json",ROOT/"env/device_mapping.json",*(ROOT/"configs").glob("*.json")]
    files+=[p for folder in (ROOT/"tasks").iterdir() if folder.is_dir()
            for p in folder.iterdir() if p.is_file() and not p.name.startswith(".")]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}


def stage_costs(work, outputs):
    from agent.source_rounds import reported_usage
    from optimization.search_protocol import Ledger
    from optimization.search_providers import process_costs
    extra=outputs.get("_cost_roots",[])
    if (work/"effects.json").exists():extra=[*extra,*json.loads((work/"effects.json").read_bytes())["_cost_roots"]]
    roots={work.resolve(),*(Path(p).resolve() for p in extra)}
    ledger=Ledger()
    for root in roots:
        if not root.is_relative_to(ROOT) and not root.is_relative_to(work.resolve()):
            raise ValueError("stage cost root escapes project")
        for key,cost in process_costs(root).items():
            ledger.record(key,{**cost,"receipt":receipt(Path(key))})
        for request in root.rglob("request.json"):
            body=json.loads(request.read_bytes())
            if "model" not in body or not ({"messages","input"}&body.keys()):continue
            response=request.with_name("response.json")
            usage=reported_usage(response) if response.exists() else {}
            ledger.record("model:"+str(request),{"seconds":0,"model_tokens":usage.get("total_tokens"),
                          "model_calls":1,"receipt":receipt(request),"response":receipt(response) if response.exists() else None})
    return ledger.records


def account(state, work, outputs, *, unknown=False):
    from optimization.search_protocol import Ledger
    ledger=Ledger(state.get("cost_receipts",{}))
    for identity,cost in stage_costs(work,outputs).items():ledger.record(identity,cost)
    if unknown:ledger.record("unresolved:"+str(work),{"seconds":None,"model_tokens":0,"model_calls":0})
    state.update(cost_receipts=ledger.records,cost=ledger.summary())


def start(directory, config):
    stages=ordered(config);directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
    # Resolve only literal evidence here; stage bindings are resolved after their parents finish.
    def check(value):
        if isinstance(value,dict):
            if set(value)=={"path","sha256"}:bound(value)
            for item in value.values():check(item)
        elif isinstance(value,list):
            for item in value:check(item)
    check(config)
    identity={"schema_version":1,"config":config,"runtime":code_fingerprint()}
    import os
    if os.environ.get("HLK_DEVICE_PCI"):
        from runner.device import assigned_pci_bus_id
        identity["device_pci_bus_id"] = assigned_pci_bus_id()
    with device_slot(directory/".project.lock"):
        path=directory/"protocol.json"
        if path.exists():
            if json.loads(path.read_bytes())!=identity:raise ValueError("project identity or prepared code changed")
        else:
            save(path,identity)
            save(directory/"project.json",{"schema_version":1,"name":config["name"],"protocol":receipt(path),
                 "status":"ready","stages":{s["id"]:{"status":"pending"} for s in stages}})
    return json.loads((directory/"project.json").read_bytes())


def run(directory):
    directory=Path(directory).resolve()
    with device_slot(directory/".project.lock"):
        path=directory/"project.json";state=json.loads(path.read_bytes())
        protocol=json.loads(bound(state["protocol"]).read_bytes())
        if protocol["runtime"]!=code_fingerprint():raise ValueError("prepared project code changed")
        if protocol.get("device_pci_bus_id"):
            from runner.device import assigned_pci_bus_id
            if protocol["device_pci_bus_id"] != assigned_pci_bus_id():
                raise ValueError("project resume must use its frozen physical device")
        stages=ordered(protocol["config"]);outputs={}
        for stage in stages:
            key=stage["id"];row=state["stages"][key];work=directory/key
            if row["status"]=="completed":
                value=json.loads(bound(row["result"]).read_bytes())
                outputs[key]=value["outputs"]
                resolve(outputs[key],outputs)
        for cost in state.get("cost_receipts",{}).values():
            if cost.get("receipt"):bound(cost["receipt"])
            if cost.get("response"):bound(cost["response"])
        if state["status"] in ("completed","failed","unknown"):return state
        for stage in stages:
            key=stage["id"];row=state["stages"][key]
            if row["status"]=="completed":continue
            if (directory/".pause-requested").exists():state["status"]="paused";break
            if any(state["stages"][n]["status"]!="completed" for n in stage["needs"]):raise ValueError("dependency not complete")
            inputs=resolve(stage["inputs"],outputs)
            work=directory/key;work.mkdir(exist_ok=True)
            intent=work/"intent.json";target=work/"result.json"
            identity={"stage":key,"inputs_sha256":hashlib.sha256(canonical(inputs).encode()).hexdigest()}
            if intent.exists() and json.loads(intent.read_bytes())!=identity:raise ValueError("stage inputs changed")
            if target.exists():
                result=json.loads(target.read_bytes())
                if result["identity"]!=identity:raise ValueError("stage result identity changed")
            elif intent.exists():
                row.update(status="unknown",error="dispatch intent exists without a published stage result")
                state["status"]="unknown";account(state,work,{},unknown=True);break
            else:
                save(intent,identity);row["status"]="running";state["status"]="running";save(path,state)
                try:
                    value=HANDLERS[stage["kind"]].execute(inputs,work)
                    resolve(value,outputs)
                    result={"identity":identity,"outputs":value}
                    save(target,result)
                except StageFailed as error:
                    account(state,work,{})
                    row.update(status="failed",error=str(error)[:2000]);state["status"]="failed";save(path,state);break
                except (ValueError,RuntimeError,OSError,TimeoutError) as error:
                    account(state,work,{},unknown=True)
                    row.update(status="unknown",error=str(error)[:2000]);state["status"]="unknown";save(path,state);break
            account(state,work,result["outputs"])
            outputs[key]=result["outputs"];row.update(status="completed",result=receipt(target))
            state["status"]="ready";save(path,state)
        if all(r["status"]=="completed" for r in state["stages"].values()):state["status"]="completed"
        save(path,state);return state


def main():
    load_handlers()
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation",choices=("plan","start","run","show","pause","resume","capabilities","export"))
    cli.add_argument("path",type=Path,nargs="?");cli.add_argument("destination",type=Path,nargs="?")
    args=cli.parse_args()
    if args.operation=="capabilities":
        from runner.task_registry import registered_task_keys
        value={"schema_version":1,"stages":{k:{"required":sorted(v.required),"optional":sorted(v.optional)} for k,v in HANDLERS.items()},
               "tasks":list(registered_task_keys())}
    elif args.operation in ("plan","start"):
        config=json.loads(args.path.read_bytes())
        value={"name":config["name"],"stages":[s["id"] for s in ordered(config)]}
        if args.operation=="start":value=start(args.destination,config)
    elif args.operation=="show":value=json.loads((args.path/"project.json").read_bytes())
    elif args.operation=="pause":
        (args.path/".pause-requested").touch();value={"status":"pause_requested"}
    elif args.operation=="export":
        from optimization.evidence_bundle import export
        value=export(args.path,args.destination)
    else:
        if args.operation=="resume":(args.path/".pause-requested").unlink(missing_ok=True)
        value=run(args.path)
    print(json.dumps(value,ensure_ascii=False))


if __name__=="__main__":
    from agent.project import main as project_main
    project_main()
