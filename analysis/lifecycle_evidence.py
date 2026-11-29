"""Bind static, lexical, compiled and measured facts to one source candidate."""
from analysis.device_resources import bound_package
from analysis.lifetimes import compiled_lifetimes
from analysis.lifecycle_models import get_model
from analysis.source_lifetimes import extract
from runner.observation import digest
from runner.task_registry import get_task_adapter


def analyze(candidate,shape,plan,*,report=None,profile=None,pmc=None):
    adapter=get_task_adapter(candidate.manifest["task_key"])
    if candidate.manifest["task_hash"]!=adapter.contract_descriptor()["task_hash"]:
        raise ValueError("candidate numerical contract changed")
    env={**dict(zip((x.lower() for x in adapter.task.dimensions),shape)),
         **dict(zip(adapter.task.dimensions,shape)),"threads":plan["threads"],"block":plan["block"]}
    lexical=extract(candidate.files,env)
    model=get_model(adapter.key)
    static=model.analyze(candidate,shape,plan) if model else None
    if static is not None:
        static={**static,"lifetimes":[life.to_dict() for life in static["lifetimes"]]}
    result={"schema_version":1,"task":adapter.key,"task_hash":candidate.manifest["task_hash"],
            "candidate":candidate.id,"manifest_sha256":candidate.manifest_sha256,
            "source_files":candidate.manifest["files"],"shape":list(shape),"plan":plan,
            "hardware_resources":None,
            "source_lexical":lexical,"static_model":static,"compiled_graph":None,"hardware_profile":None,
            "coverage":{"static_model":"matched" if static else "unknown source structure",
                        "source_lexical":"explicit declarations only"}}
    if report is not None:
        if (report.get("source_candidate_id")!=candidate.id or report.get("source_manifest_sha256")!=candidate.manifest_sha256
                or report.get("task_hash")!=candidate.manifest["task_hash"]):
            raise ValueError("compiled observation belongs to another source")
        if report["plan"]!={key:plan[key] for key in ("block","threads")}:
            raise ValueError("compiled observation uses another execution plan")
        _,package,bundle=bound_package(report)
        key="x".join(map(str,shape))
        case=bundle["cases"][key]
        compiled=compiled_lifetimes(case)
        compiled["package_sha256"]=digest(package)
        result["compiled_graph"]=compiled
        if static:
            expected=static["summary"]["peaks"].get("logical_stage:invocation:workspace",0)
            observed=compiled["summary"]["peaks"].get("launch:invocation:workspace",0)
            def error(a,b):
                return {"estimate":a,"observed":b,"absolute_error":a-b,
                        "relative_error":(a-b)/b if b else 0 if a==0 else None}
            result["calibration"]={"launch_count":error(static["kernel_launches"],len(compiled["launches"])),
                "workspace_use_peak":error(expected,observed),
                "reserved_workspace":error(sum(r["bytes"] for r in static["lifetimes"] if r["storage"]=="workspace"),
                                             compiled["reserved_workspace_bytes"]),
                "onchip_comparison":"logical declarations and dynamic shared launch bytes measure different quantities"}
    if profile is not None:
        from agent.source_workflow import load_profile_context
        _,_,baseline,_,owner,_=load_profile_context(profile)
        if owner.id!=candidate.id or baseline["plan"]!={key:plan[key] for key in ("block","threads")}:raise ValueError("profile belongs to another source")
        import json
        from pathlib import Path
        raw=json.loads((Path(profile)/"analysis.json").read_bytes())
        if raw["shape"]!=list(shape):raise ValueError("profile shape differs")
        result["hardware_profile"]={"evidence_level":"hardware_profile","analysis_sha256":digest(Path(profile)/"analysis.json"),
            "trace_sha256":raw["trace_sha256"],"profiled_calls":raw["profiled_calls"],"kernel_calls":raw["kernel_calls"],
            "launch_configurations":raw["launch_configurations"],"hardware_counters":raw["hardware_counters"],
            "kernel_median_us":raw["kernel_timing"]["median_us"],"normal_benchmark":False,
            "scope":"instrumented activity; kernel time cannot substitute normal-call timing"}
        if result["compiled_graph"] is not None:
            result["profile_launch_count_matches"]=(raw["kernel_calls"]==raw["profiled_calls"]*len(result["compiled_graph"]["launches"]))
    if pmc is not None:
        import json
        from pathlib import Path
        path=Path(pmc["path"])
        if digest(path)!=pmc["sha256"]:raise ValueError("PMC resource evidence changed")
        facts=json.loads(path.read_bytes())
        if facts.get("candidate")!=candidate.id or facts.get("source_manifest_sha256")!=candidate.manifest_sha256:
            raise ValueError("PMC resources belong to another source")
        if facts.get("case")!="x".join(map(str,shape)):
            raise ValueError("PMC resources belong to another shape specialization")
        if result["compiled_graph"] is None:
            raise ValueError("PMC resource attachment requires bound compiled evidence")
        if facts.get("package_sha256")!=result["compiled_graph"]["package_sha256"] or facts.get("device_pci_bus_id")!=report["device"]["pci_bus_id"]:
            raise ValueError("PMC package or device differs from the evaluation")
        result["hardware_resources"]={"evidence":pmc,**facts}
    return result
