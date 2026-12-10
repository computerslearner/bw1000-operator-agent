"""Freeze and replay the accepted K.7 generation release without model requests."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from agent.generation_evidence import checked, read, ref, model_lineage
from optimization.candidates import CandidateStore
from runner.contract import ROOT
from runner.process import save

RELEASE = ROOT / "results/engineering/p2/generation_release"
DEST = RELEASE / "revalidation"
WORK = ROOT / "temp/2026-11-30-bw1000-workloads/post-migration-generation/seven-task-fresh-seeds/verified-entry/k7-completion/release/revalidation"
SEEDS = (68603, 68629)
VERSION = "generation-K7-0bfbd77d2843"


def ensure_same(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("immutable file changed: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def copy_file(source, destination):
    ensure_same(destination, Path(source).read_bytes())
    return ref(destination)


def assert_release(summary):
    if summary["version"] != VERSION:
        raise ValueError("release pointer does not identify the requested version")
    for name, sha in summary["deployment"]["files"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != sha:
            raise ValueError("deployed release file changed: " + name)


def check_model_budget(plan):
    if plan.get("model_call_budget") != 0 or plan.get("source_mutation") is not False:
        raise ValueError("saved-source replay cannot dispatch a model or mutate source")


def create_cases(task, metadata, config):
    from agent.generation_boundaries import specs
    from agent.generation_witnesses import EXACT
    from runner.generation_revalidation import cpu_inputs
    from runner.weekly import tensor_hash
    rows, seen = [], {}
    tolerance = metadata["input_standard"]["tolerance"]
    tolerance = {k: tolerance[k] for k in ("atol", "rtol")}

    def add(case, origin):
        case = dict(case)
        case.setdefault("seed", 0)
        case.setdefault("pattern", "uniform")
        case.setdefault("lifecycle", True)
        case.setdefault("nondefault_stream", case["seed"] == SEEDS[0])
        exact = case.get("witness") in EXACT or "consumer" in case.get("boundary", {})
        case["tolerance"] = dict(atol=0., rtol=0.) if exact else tolerance
        sha = tensor_hash(*cpu_inputs(task, case))
        if case.get("input_sha256") and case["input_sha256"] != sha:
            raise ValueError("registered public input digest differs")
        case["input_sha256"] = sha
        key = (tuple(case["shape"]), sha, tuple(case["tolerance"].values()))
        if key in seen:
            seen[key]["origins"].append(origin)
            return
        case["id"] = "C" + str(len(rows)+1).zfill(3)
        case["origins"] = [origin]
        rows.append(case)
        seen[key] = case

    geometry = metadata["shape_standard"]
    shapes = [list(r[d] for d in task.dimensions) for r in geometry["development"]]
    shapes.extend(geometry["engineering_shapes"])
    for shape in sorted({tuple(s) for s in shapes}):
        for seed in SEEDS:
            add(dict(shape=list(shape), seed=seed), "new-input-development-or-engineering")
    catalog = read(task.directory/"cases.json")
    for row in catalog["specials"]:
        add(dict(shape=[row[d] for d in task.dimensions], seed=row["seed"], pattern=row["pattern"]),
            "registered-special-" + row["case_id"])
    freeze = read(ROOT/"results/research/generation-engineering-v1/freeze.json")["tasks"][task.key]
    for c in freeze["cases"]:
        if c.get("witness"):
            add(dict(shape=c["shape"], witness=c["witness"]), "registered-engineering-witness")
    profile = config["model"].get("generation_validation_profile", config["model"].get("validation_profile"))
    from agent.generation_evidence import validation_profile
    state = read(ROOT/"results/source_generation"/metadata["selected"]["id"]/"generation.json")
    for boundary in specs(task.key, validation_profile(state)):
        add(dict(shape=boundary["shape"], boundary=boundary), "registered-precision-boundary")
    if task.key == "reduce_sum_v1":
        for position in (0, 255, 256, 511, 512, 768):
            add(dict(shape=[3, 769], one_hot=position), "registered-cross-tile-one-hot")
    if task.key == "matmul_bias_silu_v1":
        for name in ("matmul_bias_silu_public_projection_v1.json",
                     "matmul_bias_silu_public_eightway_v1.json",
                     "matmul_bias_silu_public_tail_v1.json",
                     "matmul_bias_silu_width_checks_v3.json"):
            public = read(ROOT/"configs"/name)
            for c in public["cases"]:
                add(dict(shape=c["shape"], seed=c["seed"], input_sha256=c["input_sha256"],
                         bias_override=dict(column=c["position"][1], value=c["bias"])), name)
                for seed in SEEDS:
                    add(dict(shape=c["shape"], seed=seed), "new-input-"+name)
    return rows


def freeze():
    plan_path = DEST/"plan.json"
    if plan_path.exists():
        plan = read(plan_path)
        check_model_budget(plan)
        return plan
    summary = read(RELEASE/"summary.json")
    assert_release(summary)
    DEST.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    frozen = WORK/"frozen"
    archive = WORK.parent/"evidence.zip"
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith((".json", ".jsonl")):
                text = z.read(name).decode("utf8")
                if any(re.search(r"\b"+str(seed)+r"\b", text) for seed in SEEDS):
                    raise ValueError("new seed appears in the archived release: " + name)
    evidence = copy_file(archive, frozen/"release-evidence.zip")
    copy_file(RELEASE/"summary.json", DEST/"release.json")
    source_zip = copy_file(RELEASE/"sources.zip", frozen/"sources.zip")
    runtime = {}
    for name, sha in summary["deployment"]["files"].items():
        copied = copy_file(ROOT/name, frozen/"runtime"/name)
        assert copied["sha256"] == sha
        runtime[name] = copied
    entry = copy_file(Path(__file__), frozen/"harness"/"controller.py")
    worker = copy_file(ROOT/"runner/generation_revalidation.py", frozen/"harness"/"worker.py")
    from runner.task_registry import get_task_adapter
    tasks = {}
    for key, item in summary["tasks"].items():
        if key == "swiglu_fp16_v1":
            continue
        candidate = CandidateStore().load(item["selected"]["candidate"])
        state = read(ROOT/"results/source_generation"/item["selected"]["id"]/"generation.json")
        assert model_lineage(state) == item["selected"]["rebuild"]
        target = frozen/"candidates"/key
        copies = {p.relative_to(candidate.directory).as_posix():copy_file(p,target/p.relative_to(candidate.directory))
                  for p in candidate.directory.rglob("*") if p.is_file()}
        validation = read(checked(state["independent_validation"]))
        package = copy_file(checked(validation["references"]["package"]), frozen/"packages"/(key+".json"))
        adapter = get_task_adapter(key)
        config = read(checked(state["config"]))
        cases = create_cases(adapter.task, item, config)
        tasks[key] = dict(task=key,candidate=candidate.id,manifest=candidate.manifest_sha256,
            files=copies,entry=str(target/"source"/candidate.manifest["entry"]),
            source_sha256=candidate.manifest["files"][candidate.manifest["entry"]],
            plan=state["plan"],historical={k:item[k] for k in ("first_passed","budget_passed","denominator")},
            original=item["selected"],old_device_package=package,cases=cases,
            tolerance={k:item["input_standard"]["tolerance"][k] for k in ("atol","rtol")},
            shapes=sorted([list(s) for s in {tuple(c["shape"]) for c in cases}]))
    negatives = []
    definitions = [
        ("tail-layout","matmul_bias_silu_v1","9653c4bd8993bb6473af6b5009ef9f735a25cc3efbf72e8ed24482fb65161d3a","compile_error"),
        ("forward-long-k","matmul_bias_silu_v1","45125ea563829eb0433f076b9df2b41d3c785ac04366dca74305016dc2571f32","numeric_fail"),
        ("conditional-stop","matmul_bias_silu_v1","a135fe5d7afb391f6971cb5ea91a9ffc2ac0a7aa083797ac1c3e79070bf7896e","numeric_fail"),
        ("uncentered-variance","layernorm_compat_v1","3634ca545eacde37062fe5e0bbbd4cd81597da8283c0359cdc54158259ecf653","numeric_fail"),
    ]
    for name, key, cid, expected in definitions:
        candidate = CandidateStore().load(cid)
        target = frozen/"negative"/name
        files={p.relative_to(candidate.directory).as_posix():copy_file(p,target/p.relative_to(candidate.directory))
               for p in candidate.directory.rglob("*") if p.is_file()}
        base=tasks[key]
        if name == "tail-layout":
            cases=[c for c in base["cases"] if "matmul_bias_silu_public_tail_v1.json" in c["origins"]]
        elif key == "layernorm_compat_v1":
            cases=[c for c in base["cases"] if "boundary" in c]
        else:
            cases=[c for c in base["cases"] if any(o in c["origins"] for o in (
                "matmul_bias_silu_public_projection_v1.json","matmul_bias_silu_public_eightway_v1.json",
                "matmul_bias_silu_public_tail_v1.json"))]
        assert cases
        negatives.append(dict(name=name,task=key,candidate=cid,files=files,
            entry=str(target/"source"/candidate.manifest["entry"]),
            source_sha256=candidate.manifest["files"][candidate.manifest["entry"]],
            plan=base["plan"],tolerance=base["tolerance"],cases=cases,
            shapes=sorted([list(s) for s in {tuple(c["shape"]) for c in cases}]),expected_rejection=expected))
    plan = dict(version="saved-K7-correctness-revalidation-v1",release_version=VERSION,
        release=ref(DEST/"release.json"),publication_pointer=ref(RELEASE/"summary.json"),
        release_evidence=evidence,source_archive=source_zip,runtime=runtime,
        harness=dict(controller=entry,worker=worker),tasks=tasks,negatives=negatives,
        new_input_seeds=list(SEEDS),new_seeds_absent_from_release_archive=True,
        positive_processes_per_task=2,negative_processes_per_source=1,model_call_budget=0,source_mutation=False,
        device_policy=dict(samples=5,confirm_samples=3,max_busy_percent=10,min_free_gib=8,
                           minimum_idle_cards_at_admission=2,locked_cards=1,same_physical_pci=True),
        protocol=dict(cpu_memory_gib=12,per_process_seconds=1200,guard_elements=16,guard_value=3.25,
            initial_tolerance="Original registered task tolerance; named existing exact-output witnesses remain exact",
            lifecycle="same input addresses, in-place input change, old output retention, independent new output",
            acceptance="All frozen cases and both fresh processes must pass; every negative must be rejected for its registered phase. Missing/error results never count as passes.",
            failure="Preserve sources, pointers, original and new results. Confirm deterministic failures in the second process, diagnose without editing the accepted sources.",
            timing="No performance measurement; compilation duration is diagnostic only"))
    check_model_budget(plan)
    save(plan_path, plan)
    print(json.dumps(dict(plan=str(plan_path),tasks={k:[len(v["shapes"]),len(v["cases"])] for k,v in tasks.items()},
                         negatives=len(negatives),model_calls=0)))
    return plan


def checked_inputs(plan):
    check_model_budget(plan)
    for binding in [plan["release"], plan["release_evidence"], plan["source_archive"],
                    *plan["runtime"].values(), *plan["harness"].values()]:
        checked(binding)
    for name,binding in plan["runtime"].items():
        local=WORK/"frozen/runtime"/name
        if hashlib.sha256(local.read_bytes()).hexdigest()!=binding["sha256"]:
            raise ValueError("replay runtime snapshot changed: "+name)
    for item in [*plan["tasks"].values(), *plan["negatives"]]:
        for binding in item["files"].values():
            checked(binding)
        if hashlib.sha256(Path(item["entry"]).read_bytes()).hexdigest()!=item["source_sha256"]:
            raise ValueError("locked source identity changed")


def scan_all():
    from runner.device_pool import MASKS, scan
    env={k:v for k,v in os.environ.items() if k not in MASKS}
    cards=json.loads(subprocess.check_output([sys.executable,"-m","runner.device_pool","--enumerate"],env=env))
    if cards!=read(ROOT/"env/device_mapping.json")["devices"]:
        raise ValueError("live eight-card PCI mapping changed")
    return cards,scan(cards)


def idle_cards(rows):
    from runner.device_pool import choose
    good=[]
    for row in rows:
        try:
            choose([r if r["pci_bus_id"]==row["pci_bus_id"] else {**r,"samples":[]} for r in rows],
                   min_free_bytes=8*2**30,max_busy=10)
        except RuntimeError:
            continue
        good.append(row)
    return good


def summarize(plan):
    tasks={}
    all_reports=[]
    for key,item in plan["tasks"].items():
        reports=[]
        for repeat in (1,2):
            p=WORK/"direct-replay"/key/str(repeat)/"result.json"
            if p.exists():
                row=read(p)
                reports.append(row)
                all_reports.append(row)
        passed=len(reports)==2 and all(r["status"]=="passed" for r in reports)
        tasks[key]=dict(candidate=item["candidate"],source_sha256=item["source_sha256"],
             manifest=item["manifest"],historical=item["historical"],
             planned_processes=2,finished_processes=len(reports),passed=passed,
             initial_checks=sum(len(r.get("observed",{}).get("rows",[])) for r in reports),
             initial_passed=sum(row.get("check",{}).get("status")=="provisional_pass" for r in reports for row in r.get("observed",{}).get("rows",[])),
             lifecycle_passed=sum(row.get("lifecycle",{}).get("status")=="provisional_pass" for r in reports for row in r.get("observed",{}).get("rows",[])),
             results=[ref(WORK/"direct-replay"/key/str(i)/"result.json") for i in (1,2) if (WORK/"direct-replay"/key/str(i)/"result.json").exists()],
             failures=[dict(process=r["repeat"],**row) for r in reports for row in r.get("observed",{}).get("rows",[])
                       if row.get("check",{}).get("status")!="provisional_pass" or row.get("lifecycle",{}).get("status")!="provisional_pass"])
    negatives=[]
    for item in plan["negatives"]:
        p=WORK/"negative-replay"/item["name"]/"result.json"
        if p.exists():
            result=read(p);observed=result.get("observed",{})
            detected=any(row.get("check",{}).get("status")==item["expected_rejection"] for row in observed.get("rows",[]))
            negatives.append(dict(name=item["name"],candidate=item["candidate"],expected=item["expected_rejection"],
                 detected=detected,erroneous_acceptance=observed.get("passed") is True,result=ref(p)))
            all_reports.append(result)
    complete=all(v["finished_processes"]==2 for v in tasks.values()) and len(negatives)==len(plan["negatives"])
    accepted=complete and all(v["passed"] for v in tasks.values()) and all(n["detected"] and not n["erroneous_acceptance"] for n in negatives)
    result=dict(plan=ref(DEST/"plan.json"),execution=ref(DEST/"execution.json"),release_version=VERSION,
        tasks=tasks,negatives=negatives,complete=complete,accepted=accepted,
        qualified_tasks=sum(v["passed"] for v in tasks.values()),required_tasks=8,
        model_calls=0,historical_scores_recomputed=False,publication_pointer_unchanged=ref(RELEASE/"summary.json")==plan["publication_pointer"],
        limitations=["Two fresh processes on one physical BW1000 are finite replay evidence, not a generation-success-rate estimate.",
                     "Only the locked representative per task is replayed. Model generation, performance and formal cross-module transfer are outside this run.",
                     "New numerical failures do not alter the frozen sources or original reported observations."],
        platform_failures=ref(DEST/"platform-failure.json") if (DEST/"platform-failure.json").exists() else None,
        frozen_source_hashes={key:item["source_sha256"] for key,item in plan["tasks"].items()})
    save(DEST/"result.json",result)
    return result


def run_job(plan,item,folder,repeat,slot):
    from optimization.device_worker import run_container,BOOT
    from optimization.isolation import container_base
    from runner.generation_revalidation import PREFIX,verdict
    folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/"result.json"
    if result_path.exists():
        return read(result_path)
    spec={key:item[key] for key in ("task","source_sha256","plan","tolerance","shapes","cases")}
    spec_path=folder/"spec.json"
    ensure_same(spec_path,(json.dumps(spec,ensure_ascii=False,indent=2)+"\n").encode())
    command,bind=container_base(folder,memory="12g")
    command[:]=[a for a in command if a!="--rm"]
    command.extend(["--env","PYTHONPATH="+str(ROOT)])
    frozen=WORK/"frozen"
    for name in (".venv","runtime","third_party"):
        bind(ROOT/name,ROOT/name)
    for name in ("runner","agent","optimization","tasks","env","configs","scripts"):
        bind(frozen/"runtime"/name,ROOT/name)
    bind(checked(plan["harness"]["worker"]),"/revalidate.py")
    bind(Path(item["entry"]).parent,"/candidate")
    bind(spec_path,"/spec.json")
    evidence=folder/"generated";evidence.mkdir(exist_ok=True)
    bind(evidence,"/evidence",readonly=False)
    started=time.time()
    result=dict(task=item["task"],candidate=item["candidate"],source_sha256=item["source_sha256"],
                repeat=repeat,spec=ref(spec_path),started_unix=started)
    try:
        log=run_container(folder,command,["/revalidate.py","--source","/candidate/"+Path(item["entry"]).name,
                  "--spec","/spec.json","--evidence","/evidence"],1200,slot)
        observed=[json.loads(line[len(PREFIX):]) for line in log.read_text().splitlines() if line.startswith(PREFIX)]
        if len(observed)!=1:
            raise ValueError("worker must emit exactly one complete observation")
        observed=observed[0]
        execution=read(DEST/"execution.json")
        if observed["device"]["pci_bus_id"]!=execution["pci"] or observed["source_sha256"]!=item["source_sha256"]:
            raise ValueError("worker source or device differs from frozen binding")
        expected={c["id"]:c for c in spec["cases"]}
        if any(row["id"] not in expected or row["input_sha256"]!=expected[row["id"]]["input_sha256"] for row in observed["rows"]):
            raise ValueError("worker input differs from frozen input")
        passed=verdict(observed["rows"],spec["cases"])
        if passed is not observed["passed"]:
            raise ValueError("worker verdict disagrees with rows")
        result.update(status="passed" if passed else "correctness_failed",observed=observed,log=ref(log))
    except Exception as error:
        result.update(status="verification_error",error=str(error))
        for name in ("process.log","process.json","container-state.json"):
            if (folder/name).exists():
                result[name]=ref(folder/name)
    result.update(finished_unix=time.time(),container_id=(folder/"container.cid").read_text().strip() if (folder/"container.cid").exists() else None)
    save(result_path,result)
    return result


def run():
    from contextlib import ExitStack
    from optimization.jobs import device_slot
    from runner.device_pool import binding_environment,scan
    plan=freeze()
    checked_inputs(plan)
    execution_path=DEST/"execution.json"
    executor=WORK/"frozen/harness/runtime-executor.py"
    copy_file(Path(__file__),executor)
    with device_slot(WORK/".controller.lock"):
        deadline=time.monotonic()+1800
        while True:
            cards,rows=scan_all()
            now=time.time_ns()
            record=WORK/("card-admission-"+str(now)+".json")
            eligible=idle_cards(rows)
            save(record,dict(observations=rows,eligible=[r["pci_bus_id"] for r in eligible],required_free_cards=2))
            if execution_path.exists():
                prior=read(execution_path)
                eligible=[r for r in eligible if r["pci_bus_id"]==prior["pci"]] if len(eligible)>=2 else []
            elif len(eligible)<2:
                eligible=[]
            eligible.sort(key=lambda r:(r["pci_bus_id"]!="0000:9e:00.0",max(s["gpu_busy_percent"] for s in r["samples"])))
            with ExitStack() as stack:
                chosen=None
                for card in eligible:
                    try:
                        fd=stack.enter_context(device_slot(ROOT/"results/source_optimization"/(".card-"+card["pci_bus_id"].replace(":","_")+".lock")))
                    except RuntimeError:
                        continue
                    fresh=scan(cards,samples=3)
                    remaining=idle_cards(fresh)
                    if len(remaining)<2 or card["pci_bus_id"] not in {r["pci_bus_id"] for r in remaining}:
                        stack.close()
                        continue
                    chosen=card
                    save(record,dict(observations=rows,confirmed=fresh,selected=card["pci_bus_id"],
                        idle_alternatives=[r["pci_bus_id"] for r in remaining if r["pci_bus_id"]!=card["pci_bus_id"]],
                        only_locked_card=card["pci_bus_id"]))
                    break
                if chosen is not None:
                    os.environ.update(binding_environment(chosen))
                    execution=dict(plan=ref(DEST/"plan.json"),executor=ref(executor),pci=chosen["pci_bus_id"],
                        admission=ref(record),model_calls=0,frozen_worker=plan["harness"]["worker"])
                    if execution_path.exists():
                        prior=read(execution_path)
                        if prior["plan"]!=execution["plan"] or prior["pci"]!=execution["pci"] or prior["executor"]!=execution["executor"]:
                            raise ValueError("resumed execution identity changed")
                    else:
                        save(execution_path,execution)
                    for key,item in plan["tasks"].items():
                        for repeat in (1,2):
                            folder=WORK/"direct-replay"/key/str(repeat)
                            if not (folder/"result.json").exists():
                                folder.parent.mkdir(parents=True,exist_ok=True)
                                save(folder.parent/(str(repeat)+"-load.json"),dict(observations=scan(cards),pci=chosen["pci_bus_id"]))
                            completed=run_job(plan,item,folder,repeat,fd)
                            summarize(plan)
                            if completed["status"]=="verification_error":
                                raise RuntimeError("Inspect platform failure before continuing: "+str(folder))
                    for item in plan["negatives"]:
                        completed=run_job(plan,item,WORK/"negative-replay"/item["name"],1,fd)
                        summarize(plan)
                        if completed["status"]=="verification_error":
                            raise RuntimeError("Inspect negative replay platform failure: "+item["name"])
                    checked_inputs(plan)
                    result=summarize(plan)
                    if not result["publication_pointer_unchanged"]:
                        raise ValueError("original release pointer changed")
                    print(json.dumps(dict(complete=result["complete"],accepted=result["accepted"],tasks=result["qualified_tasks"],model_calls=0)))
                    return result
            if time.monotonic()>=deadline:
                raise RuntimeError("no admissible single-card window with a second idle card; plan preserved")
            time.sleep(20)


def verify():
    plan=read(DEST/"plan.json");checked_inputs(plan)
    execution=read(DEST/"execution.json");checked(execution["executor"])
    result=summarize(plan)
    if not result["complete"] or not result["publication_pointer_unchanged"]:
        raise ValueError("replay is incomplete or publication changed")
    for item in result["tasks"].values():
        for binding in item["results"]:
            data=read(checked(binding))
            if data.get("log"):
                checked(data["log"])
    print(json.dumps(dict(complete=True,qualified_tasks=result["qualified_tasks"],accepted=result["accepted"],model_calls=0)))

def prepare_replay(name):
    global DEST,WORK
    if not name or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",name) is None:
        raise ValueError("provide a distinct replay name using letters, digits, hyphen or underscore")
    original_dest,original_work=DEST,WORK
    plan=read(original_dest/"plan.json");check_model_budget(plan)
    destination=original_dest/"replications"/name
    work=original_work/"replications"/name
    if (destination/"plan.json").exists():
        if (destination/"plan.json").read_bytes()!=(original_dest/"plan.json").read_bytes():
            raise ValueError("replication already belongs to a different frozen plan")
    else:
        if work.exists():
            raise ValueError("unregistered replication workspace already exists")
        work.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(original_work/"frozen",work/"frozen",ignore=shutil.ignore_patterns("runtime-executor.py"))
        ensure_same(destination/"plan.json",(original_dest/"plan.json").read_bytes())
        save(destination/"origin.json",dict(plan=ref(original_dest/"plan.json"),name=name,
             scope="New processes, same immutable sources and frozen cases; zero model calls."))
    DEST,WORK=destination,work
    return destination,work

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("freeze","run","verify","replay"))
    cli.add_argument("--name")
    cli.add_argument("--prepare-only",action="store_true")
    args=cli.parse_args()
    if args.action=="replay":
        destination,work=prepare_replay(args.name)
        if args.prepare_only:
            print(json.dumps(dict(destination=str(destination),work=str(work),model_calls=0)))
        else:
            run()
    elif args.action=="freeze":
        freeze()
    elif args.action=="run":
        run()
    else:
        verify()


if __name__=="__main__":
    main()
