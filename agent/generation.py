"""Generate a root source bundle and evaluate it against the registered HCU contract."""
import argparse
import difflib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.advisor import Advisor
from agent.generation_boundaries import DEFAULT_PROFILE, PROFILES, RESIDUAL_PROFILE
from optimization.candidates import (CandidateStore, FILE_LIMIT, SOURCE_LIMIT, encode_unified_diff, source_name,
                                     validate_entry, write_sources)
from optimization.device_worker import compile_package, input_geometry, score
from optimization.jobs import device_slot
from runner.contract import ROOT, report_run_id
from runner.observation import digest, observation_task
from runner.process import save
from runner.task_registry import get_task_adapter, read_catalog
from runner.weekly import development_inputs

RUNS = ROOT / "results/source_generation"
CONFIG = ROOT / "configs/source_generation.json"  # Explicit historical/replay default; bytes retained.
CONTRACT_CONFIG = ROOT / "configs/source_generation_contract.json"
INDEPENDENT_TASKS=frozenset(('add_relu_fp16_v1','reduce_sum_v1','softmax_v1','rmsnorm_v1','matmul_v1','residual_rmsnorm_v1','matmul_bias_silu_v1','layernorm_compat_v1','swiglu_fp16_v1'))


def config_for(task, *, mode='model', config_path=None):
    """Route only new implicit eight-task model runs; bound runs never consult this."""
    if mode not in ('model','registered','replay'):raise ValueError('unknown generation mode')
    if config_path is not None:
        return Path(config_path).resolve()
    if mode == 'model' and task == 'matmul_bias_silu_v1':
        return ROOT / 'configs/source_generation_projection_flexible.json'
    if mode == 'model' and task == 'residual_rmsnorm_v1':
        return ROOT / 'configs/source_generation_residual_rounding.json'
    if mode == 'model' and task == 'layernorm_compat_v1':
        return ROOT / 'configs/source_generation_layernorm_v3.json'
    return CONTRACT_CONFIG if mode == 'model' and task in INDEPENDENT_TASKS else CONFIG

EXAMPLES = {"op01_f32_weekly_v2": "kernels/hcu/reduce_sum_fp32.py",
            "op02_f32_weekly_v2": "kernels/hcu/add_relu_fp32.py",
            "add_relu_fp16_v1": "kernels/hcu/reduce_sum_fp16.py",
            "reduce_sum_v1": "kernels/hcu/add_relu_fp16.py",
            "softmax_v1": "kernels/hcu/reduce_sum_fp16.py",
            "rmsnorm_v1": "kernels/hcu/reduce_sum_fp16.py",
            "matmul_v1": "kernels/hcu/reduce_sum_fp16.py",
            "residual_rmsnorm_v1": "kernels/hcu/reduce_sum_fp16.py",
            "matmul_bias_silu_v1": "kernels/hcu/reduce_sum_fp16.py",
            "layernorm_compat_v1": "kernels/hcu/reduce_sum_fp16.py"}
SYSTEM = """请从任务契约生成可编译的完整 TileLang HCU 源码。参考函数描述计算语义，
另一算子的设备源码只展示当前版本支持的 TileLang API。入口定义 build(*shape, block=..., threads=...)，
返回可用 (*inputs, output) 调用的已编译内核，覆盖所有有效元素及尾部，输出由调用方分配。
遵循示例的显式 Tensor 签名和编译 API。返回 JSON，files 中给出完整文件，入口可相对导入其他文件。
build_notes 和 reason 写简短说明，不执行构建说明。"""
TEXT = {"type": "string"}
SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["entry", "files", "build_notes", "reason"],
          "properties": {"entry": TEXT, "build_notes": TEXT, "reason": TEXT,
                         "files": {"type": "array", "items": {"type": "object",
                                   "required": ["path", "content"], "additionalProperties": False,
                                   "properties": {"path": TEXT, "content": TEXT}}}}}


def generation_advisor(config):
    if config.get("generation_policy")=="contract_source_v6":
        from agent.generation_contract import ContractSourceAdvisor
        return ContractSourceAdvisor(config)
    if config.get("generation_output", "bundle") == "bundle":
        return Advisor(config, system=SYSTEM, response_schema=SCHEMA)
    if config["generation_output"]=="source_lines_json":
        from agent.json_module import SourceLinesAdvisor,LINES_SCHEMA,LINES_SYSTEM
        return SourceLinesAdvisor(config,system=LINES_SYSTEM,response_schema=LINES_SCHEMA)
    if config["generation_output"]=="module_json":
        from agent.json_module import JsonModuleAdvisor,MODULE_SCHEMA,MODULE_SYSTEM
        return JsonModuleAdvisor(config,system=MODULE_SYSTEM,response_schema=MODULE_SCHEMA)
    if config["generation_output"] != "python_module":
        raise ValueError("unsupported source generation output for this API")
    from agent.python_module import PythonModuleAdvisor
    instruction = """请输出一个完整可编译的 Python TileLang HCU 模块。最终答复只写源码，保留每一行和 Python 缩进。
根据任务 reference、input_order、shape_axes 和给定 plan 实现顶层 build，接口遵循 example。
返回可用 (*inputs, output) 调用的已编译内核，覆盖尾部；输出由调用方分配。
沿用 example 中当前版本的 Tensor 签名与编译 API。给出所有实现代码。"""
    if config.get("generation_policy")=="complete_module_v3":
        instruction+="\nFinal channel is source code only. Do not repeat reasoning in final text. No task-name dispatch, imported project kernels, preset answers or PyTorch reference/library fallback. Finish with # END_GENERATED_MODULE."
    return PythonModuleAdvisor(config, system=instruction)


def read(path):
    return json.loads(path.read_bytes())


def context(adapter, *, include_contract=False, policy=None, feedback=None, algorithm_family=None):
    generation_policy=policy
    _, policy = adapter.load_contract("all")
    contract = read(adapter.directory / "cases.json")
    reference = adapter.directory / "reference.py"
    binding=read_catalog()[adapter.key].get("generation")
    if (not isinstance(binding,dict) or not {"version","example","plan"}<=set(binding)
            or set(binding)-{"version","example","plan","numeric_probe"} or binding["version"]!=1):
        raise ValueError("task has no supported generation binding")
    example=(ROOT/binding["example"]).resolve()
    if not example.is_relative_to(ROOT/"kernels") or example== (ROOT/adapter.default_source).resolve():
        raise ValueError("generation example must be an independent kernel")
    env = read(ROOT / "env/environment.json")
    plan=binding["plan"]
    task = adapter.task
    payload={"task": adapter.metadata, "input_order": task.input_names, "shape_axes": task.dimensions,
            "input_dtype": task.input_dtype, "output_dtype": task.output_dtype, "plan": plan,
            "shapes": contract["shapes"], "tolerance": policy["tolerance"], "reference": reference.read_text(),
            "reference_sha256": digest(reference),
            "target": {"backend": "hcu", "tilelang": env["tilelang"]["version"],
                       "hip": env["torch"]["hip_version"]}}
    if generation_policy!="contract_source_v6":
        target=payload.pop("target")
        payload.update(example=example.read_text(),example_path=binding["example"],example_sha256=digest(example))
        payload["target"]=target
    if include_contract:
        payload["contract"]=adapter.contract_descriptor()
        payload["contract_text"]=(ROOT/policy["spec_path"]).read_text()
    if generation_policy is not None:
        if generation_policy not in ("complete_module_v3","complete_module_v4_json","complete_module_v5_lines","contract_source_v6"):raise ValueError("unsupported generation policy")
        payload["generation_policy"]=generation_policy
        api=ROOT/"docs/hcu_generation_api.md"
        payload["platform_api"]={"text":api.read_text(),"sha256":digest(api)}
        payload["output_protocol"]=("One JSON object with exactly source:string. The source value is a complete Python module ending # END_GENERATED_MODULE, no prose or fallback." if generation_policy=="complete_module_v4_json" else "One complete Python module, no prose; last line # END_GENERATED_MODULE; no placeholder or reference/library fallback.")
        if generation_policy=="complete_module_v5_lines":
            payload["output_protocol"]="Only JSON source_lines:string[]; each element is exactly one complete Python source line preserving indentation; receiver joins with newline only, last element # END_GENERATED_MODULE. No source text omitted."
    if generation_policy=="contract_source_v6":
        text=payload['platform_api']['text']
        text=text[:text.find('End every complete generated module')] if 'End every complete generated module' in text else text
        text+=chr(10)+'Generic compile interface: tilelang.compile(prim_func, target={"kind":"hcu","mcpu":arch}); arch is torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]. No operator body is supplied.'+chr(10)
        if adapter.key == "reduce_sum_v1":
            text += (
                "ReduceSum FP16 public transfer check: on 2048x8192, a single serial FP32 "
                "accumulator per row failed both uniform cases (max absolute error 6.10e-5). "
                "Avoid a long serial dependency. Use a distributed FP32 fragment of block "
                "partial sums, initialized once per row. Cover every column exactly once "
                "with masked tiles and T.Parallel over the fragment. After all tiles, "
                "T.reduce_sum(src, dst, dim=0) writes a length-one FP32 destination buffer. "
                "A length-one source cannot combine independent threads. Keep a single "
                "writer for the caller's (M,1) output. Also handle odd width 1003. "
                "A 256-element fragment accumulated 32 terms per lane at width 8192 "
                "and missed a near-zero CPU FP32 reference by 1.09673e-5. For long rows "
                "(N >= 4096) bound the serial chain to at most eight inputs by using "
                "a 1024-element distributed FP32 fragment and matching tile stride. "
                "Choose this tile at build time. Keep the supplied block for shorter rows "
                "and the supplied threads for the launch. Never branch on values or seeds.\n"
            )
        if adapter.key == "matmul_bias_silu_v1":
            text += ("TileLang loop variables from T.serial and T.Parallel are IR values. "
                     "Index a Python list or tuple only with a host integer. For a dynamic group, "
                     "express the tile count with integer IR arithmetic. Within a parallel output lane "
                     "initialize the owned scalar directly. T.fill/T.clear act on a whole tile.\n")
        axes = ", ".join(task.dimensions)
        inputs = ", ".join([*task.input_names, "output"])
        text += (f"Caller ABI: build({axes}, block={plan['block']}, threads={plan['threads']})"
                 f" returns a callable invoked as kernel({inputs}). "
                 "Shape arguments are positional. Both launch parameters are passed by keyword.\n")
        from hashlib import sha256
        payload['platform_api']={'text':text,'sha256':sha256(text.encode()).hexdigest()}
        payload['output_protocol']='Entire reply must be a complete original Python module, stop + AST + unique build + interface + isolation/numerics/evaluation validation. End comment optional; no trimming, extraction, byte completion or library fallback.'
        payload['independent_generation']='No complete kernel examples, target implementations, source retrieval, or registered answers. Public API and mathematical reference only. Speed is not an acceptance gate.'
        if algorithm_family is not None:
            from agent.generation_family_contract import family_contract
            family = family_contract(algorithm_family)
            payload['algorithm_family'] = {
                'family_id': algorithm_family,
                'description': family['description'],
                'required_markers': list(family['required_markers']),
                'forbidden_markers': list(family['forbidden_markers']),
                'scaffold_rules': list(family['scaffold']),
                'instruction': 'Keep the algorithm family distinction while satisfying all API and numerical rules. Do not use the other family as a fallback.'
            }
    if feedback is not None:
        if feedback not in ('targeted_v1','source_v2','ownership_v1','device_overload_v1'):raise ValueError('unknown generation feedback')
        hints=ROOT/'docs/hcu_generation_diagnostics.md'
        payload['shared_api_diagnostics']={'text':hints.read_text(),'sha256':digest(hints)}
        if feedback in ('source_v2','ownership_v1'):
            from agent.generation_source_diagnostics import API_FACTS
            from hashlib import sha256
            text=hints.read_text()+'\n'+API_FACTS+'\n'
            if feedback=='ownership_v1':
                from agent.generation_parallel_writes import GUIDANCE
                text+=GUIDANCE+'\n'
            payload['shared_api_diagnostics']={'text':text,'sha256':sha256(text.encode()).hexdigest()}
    return payload


def register(task_key, response, directory, *, algorithm_family=None):
    if not isinstance(response, dict) or set(response) != set(SCHEMA["required"]):
        raise ValueError("incomplete generation response")
    for key in ("entry", "build_notes", "reason"):
        if not isinstance(response[key], str) or not response[key].strip():
            raise ValueError("missing " + key)
    entries = response["files"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= FILE_LIMIT:
        raise ValueError("invalid source file count")
    files = {}
    for item in entries:
        if not isinstance(item, dict) or set(item) != {"path", "content"} or not isinstance(item["content"], str):
            raise ValueError("invalid source file")
        name = source_name(item["path"])
        if name in files:
            raise ValueError("duplicate source file")
        files[name] = item["content"].encode()
    if sum(map(len, files.values())) > SOURCE_LIMIT:
        raise ValueError("source package too large")
    entry = response["entry"].removesuffix(":build")
    validate_entry(entry, files)
    from agent.source_preflight import validate_sources
    adapter=get_task_adapter(task_key)
    if algorithm_family is not None:
        from agent.generation_family_contract import validate_family_source
        family_rows = validate_family_source(files[entry], algorithm_family)
        if family_rows:
            first = family_rows[0]
            raise ValueError(f"algorithm family {algorithm_family} {first['kind']}: {first['detail']}")
    result=validate_sources(files,entry,len(adapter.task.dimensions))
    save(Path(directory)/"preflight.json",{**result,"contract":adapter.contract_descriptor()})
    with TemporaryDirectory(dir=directory) as staging:
        root = Path(staging) / "source"
        write_sources(root, files)
        return CandidateStore().register(task_key, root, entry, [name for name in files if name != entry])


class EvaluationBindingError(ValueError):
    """Scored evidence does not match the evaluation requested by the controller."""


def evaluate(work, adapter, candidate, plan, run_id, *, check_only=False):
    import torch
    torch.set_num_threads(1)
    rows, policy = adapter.load_contract("all")
    from runner.device import assigned_pci_bus_id
    device = assigned_pci_bus_id()
    with device_slot(wait_seconds=900) as slot:
        _, _, inputs = development_inputs(adapter.task, rows)
        ctx = {"task_key": adapter.key, "inputs": inputs, "plan": plan, "device": {"pci_bus_id": device}}
        geometry = input_geometry(adapter.task, inputs)
        timeout = policy["worker_timeout_seconds"]
        package = compile_package(work / "compile", candidate, ctx, timeout, slot, cases=geometry, trace_shapes=True)
        binding=read_catalog()[adapter.key]["generation"].get("numeric_probe")
        if binding is not None:
            from agent.numeric_probes import verify
            verify(work/"numeric-probe",package,binding,candidate,slot)
        args = ["--task", adapter.key, "--candidate-id", candidate.id, "--scope", "all"]
        if check_only:args.append("--check-only")
        for key, value in plan.items():
            args.extend(["--" + key, str(value)])
        path, report = score(work / "score", "runner.evaluate", args, run_id, [package], ctx, timeout, slot)
    if (report.get("source_candidate_id") != candidate.id or report.get("source_manifest_sha256") != candidate.manifest_sha256
            or report.get("plan") != plan):
        raise EvaluationBindingError("evaluation candidate binding mismatch")
    if report["status"] == "provisional_pass":
        _, timing_rows = observation_task(report, full=True)
        if report["device"]["pci_bus_id"] != device:
            raise EvaluationBindingError("evaluation PCI device differs from the requested device")
        if report["inputs"] != inputs:
            raise EvaluationBindingError("evaluation input manifest or cases differ from the prepared inputs")
        if not check_only and len(report["timing"].get("shapes", [])) != len(timing_rows):
            raise EvaluationBindingError("evaluation is missing requested timing shapes")
    return path, report


def prepare(task, *, run_id=None, config_path=None, replay=None):
    adapter = get_task_adapter(task)
    config_path = config_for(task,mode='replay' if replay is not None else 'model',config_path=config_path)
    config = read(config_path)["model"]
    prompt = context(adapter, include_contract=True, policy=config.get("generation_policy"),
                     feedback=config.get("generation_feedback"), algorithm_family=config.get("algorithm_family"))
    if config.get("generation_public_projection") is not None:
        from agent.generation_projection import context as projection_context
        prompt = projection_context(prompt, config["generation_public_projection"])
    request = generation_advisor(config).request_data(prompt)
    folder = RUNS / report_run_id(run_id)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "prepared_request.json", request)
    save(folder / "prompt.json", prompt)
    state = {"schema_version":2, "id": folder.name, "task": task, "plan": prompt["plan"], "stage": "prepare",
             "status": "awaiting_model", "model_calls": 0, "origin": "model",
             "config": {"path": str(config_path), "sha256": digest(config_path)},
             "prepared_sha256": digest(folder / "prepared_request.json")}
    if config.get("generation_policy") == "contract_source_v6":
        state["requires_direct_source"] = True
    if replay is not None:
        save(folder / "replay.json", replay)
        state.update(status="replay_ready", origin="replay", replay_sha256=digest(folder / "replay.json"))
    save(folder / "generation.json", state)
    return state


def resume(run_id, *, defer_device=False):
    folder = RUNS / report_run_id(run_id)
    if not (folder / "generation.json").is_file():
        raise ValueError("unknown generation run")
    with device_slot(folder / ".generation.lock"):
        state = read(folder / "generation.json")
        if state.get("schema_version")==2:
            from agent.generation_flow import execute
            if defer_device:
                return execute(folder,state,defer_device=True)
            return execute(folder,state)
        if defer_device:
            raise ValueError("device deferral requires schema version 2")
        if state["status"] not in ("awaiting_model", "replay_ready"):
            if state["status"] == "running":
                raise RuntimeError("interrupted generation; inspect the recorded stage before retrying")
            return state
        return execute(folder, state)


def execute(folder, state):
    record = folder / "generation.json"
    task = state["task"]
    adapter = get_task_adapter(task)
    prompt = context(adapter)
    config_path = Path(state["config"]["path"])
    if digest(config_path) != state["config"]["sha256"]:
        raise ValueError("prepared model configuration changed")
    config = read(config_path)["model"]
    advisor = generation_advisor(config)
    prepared = folder / "prepared_request.json"
    if digest(prepared) != state["prepared_sha256"] or read(prepared) != advisor.request_data(prompt):
        raise ValueError("prepared request differs from current context")
    try:
        if state["origin"] == "model":
            state.update(status="running", stage="generate", model_calls=1)
            save(record, state)
            started = time.monotonic()
            try:
                response, state["usage"] = advisor.propose(prompt, folder, config["timeout_seconds"])
            finally:
                state["model_seconds"] = time.monotonic() - started
        else:
            if digest(folder / "replay.json") != state["replay_sha256"]:
                raise ValueError("prepared replay changed")
            response = read(folder / "replay.json")
        state["stage"] = "register"
        candidate = register(task, response, folder)
        state.update(candidate=candidate.id, manifest_sha256=candidate.manifest_sha256,
                     stage="evaluate", evaluation_id=report_run_id())
        save(record, state)
        path, report = evaluate(folder, adapter, candidate, prompt["plan"], state["evaluation_id"])
        state.update(status=report["status"], stage="completed", evaluation=str(path), evaluation_sha256=digest(path))
    except Exception as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        save(record, state)
    return state


def repair(run_id, *, budget=3, defer_device=False):
    if not 1 <= budget <= 3:
        raise ValueError("development repair budget is 1..3 including initial generation")
    folder = RUNS / report_run_id(run_id)
    with device_slot(folder / ".generation.lock"):
        path = folder / "generation.json"
        state = read(path)
        if state.get("schema_version")==2:
            from agent.generation_flow import repair as resume_repair
            if defer_device:
                return resume_repair(folder,state,budget,defer_device=True)
            return resume_repair(folder,state,budget)
        if defer_device:
            raise ValueError("device deferral requires schema version 2")
        if state.get("origin") != "model" or state["model_calls"] == 0:
            raise ValueError("repair requires a dispatched model run")
        if state["status"] == "provisional_pass" or state["model_calls"] >= budget:
            return state
        if state["status"] == "running":
            raise RuntimeError("generation outcome is unknown; inspect prior stage")
        model_path = Path(state["config"]["path"])
        if digest(model_path) != state["config"]["sha256"]:
            raise ValueError("generation configuration changed")
        adapter = get_task_adapter(state["task"])
        advisor = generation_advisor(read(model_path)["model"])
        prompt = context(adapter)
        prepared = folder / "prepared_request.json"
        if digest(prepared) != state["prepared_sha256"] or read(prepared) != advisor.request_data(prompt):
            raise ValueError("generation contract changed")
        previous_folder = Path(state.get("attempt_directory", folder))
        if not (previous_folder / "response.json").exists():
            raise RuntimeError("prior model result unknown; no automatic redispatch")
        parent = CandidateStore().load(state["candidate"]) if state.get("candidate") else None
        feedback = {"stage":state["stage"], "status":state["status"],"error":state.get("error"),
                    "prior_files":{k:v.decode() for k,v in parent.files.items()} if parent else {},
                    "instruction":"Return a compact complete source bundle, concise reasoning and build notes. Prefer syntax used by the working example."}
        if state.get("evaluation"):
            rp = Path(state["evaluation"])
            if digest(rp) != state["evaluation_sha256"]:
                raise ValueError("prior evaluation changed")
            report = read(rp)
            feedback["failures"] = [r for r in report["correctness"].get("cases",[])
                                    if r["status"] != "provisional_pass"][:3]
        compiler = previous_folder / "compile/process.log"
        if compiler.exists():
            from agent.generation_feedback import compiler_excerpt, compiler_messages
            feedback["compiler_tail"] = compiler_excerpt(compiler_messages(compiler))
        prompt["previous_result"] = feedback
        attempt = folder / f"repair-{state['model_calls']}"
        attempt.mkdir()
        save(attempt / "parent_state.json",state)
        state.update(status="running",stage="repair_model",model_calls=state["model_calls"]+1,
                     attempt_directory=str(attempt))
        save(path,state)
        try:
            response, usage = advisor.propose(prompt,attempt,advisor.config["timeout_seconds"])
            state["usage"] = usage
            new = register(state["task"],response,attempt)
            if parent:
                if parent.manifest["entry"] != new.manifest["entry"]:
                    raise ValueError("repair must keep the registered entry")
                diff = []
                for name in sorted(parent.files.keys() | new.files.keys()):
                    old,updated = parent.files.get(name,b""),new.files.get(name,b"")
                    if old == updated:
                        continue
                    diff.extend(difflib.unified_diff(old.decode().splitlines(True),updated.decode().splitlines(True),
                                fromfile="a/"+name if name in parent.files else "/dev/null",
                                tofile="b/"+name if name in new.files else "/dev/null"))
                if not diff:
                    raise ValueError("duplicate repair source")
                new = CandidateStore().apply(state["task"],parent.id,encode_unified_diff(diff))
            for key in ("evaluation","evaluation_sha256","error"):
                state.pop(key,None)
            state.update(candidate=new.id,manifest_sha256=new.manifest_sha256,stage="evaluate",evaluation_id=report_run_id())
            save(path,state)
            rp,report = evaluate(attempt,adapter,new,state["plan"],state["evaluation_id"])
            state.update(status=report["status"],stage="completed",evaluation=str(rp),evaluation_sha256=digest(rp))
        except Exception as exc:
            state.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        finally:
            save(path,state)
        return state


def complete_evaluation(run_id):
    """Supplement a correct source with full timing, without another model request.

    Preserve the original evaluation and its correctness-only experimental scope.
    The separate stage is durable and is never automatically redispatched on ambiguity.
    """
    from agent.generation_flow import bound, bound_config, require_full_report
    from optimization.jobs import run_stage
    folder=RUNS/report_run_id(run_id)
    with device_slot(folder/".generation.lock"):
        path=folder/"generation.json";state=read(path)
        if state["status"]!="provisional_pass":
            raise ValueError("full evaluation requires a correct generated candidate")
        from agent.generation_verified import require_on_handoff
        require_on_handoff(folder, state)
        config=read(bound_config(state))['model']
        if config.get('generation_policy')=='contract_source_v6':
            from agent.generation_evidence import qualify
            qualify(state,folder)
            save(path,state)
        adapter=get_task_adapter(state["task"])
        _,rows=observation_task(read(bound({"path":state["evaluation"],"sha256":state["evaluation_sha256"]})),full=True)
        count=len(rows)
        def validated(target,report):
            require_full_report(report,state,count)
            return target,report
        original={"path":state["evaluation"],"sha256":state["evaluation_sha256"]}
        if state.get("full_evaluation"):
            ref=state["full_evaluation"];validated(bound(ref),read(bound(ref)));return ref
        report=read(bound(original))
        if report.get("timing",{}).get("shapes"):
            validated(bound(original),report);ref=original
        else:
            candidate=CandidateStore().load(state["candidate"])
            work=folder/"full-evaluation";work.mkdir(exist_ok=True)
            def invoke(stage,*args,run_id):
                return validated(*evaluate(stage,adapter,candidate,state["plan"],run_id,check_only=False))
            def recover(run_id):
                target=ROOT/"reports/evaluations"/run_id/"report.json"
                return validated(target,read(target)) if target.is_file() else None
            target,_=run_stage(work,"evaluation",[state["task"],candidate.id,state["plan"]],
                               invoke,maximum_attempts=1,recover=recover)
            ref={"path":str(target),"sha256":digest(target)}
        state["full_evaluation"]=ref;state["full_timing_available"]=True;state["deliverable"]=bool(state.get("independent_generated_deliverable",False));save(path,state)
        return ref


def recheck(run_id, *, profile=None):
    """Revalidate the same source under an explicit stronger input profile, no model call."""
    from agent.generation_evidence import ensure,qualify,validation_profile
    from agent.generation_flow import bound
    folder=RUNS/report_run_id(run_id)
    with device_slot(folder/'.generation.lock'):
        path=folder/'generation.json';state=read(path)
        if state.get('schema_version')!=2 or not state.get('candidate') or not state.get('evaluation'):raise ValueError('recheck needs a complete evaluated source')
        if profile is None:
            profile = RESIDUAL_PROFILE if state['task'] == 'residual_rmsnorm_v1' else DEFAULT_PROFILE
        if profile not in PROFILES or (profile == RESIDUAL_PROFILE and state['task'] != 'residual_rmsnorm_v1'):
            raise ValueError('invalid validation profile for this task')
        report_path=bound({'path':state['evaluation'],'sha256':state['evaluation_sha256']});report=read(report_path)
        from runner.device import assigned_pci_bus_id
        if (report['status'] not in ('provisional_pass', 'numeric_fail')
                or report['source_candidate_id'] != state['candidate']
                or report['source_manifest_sha256'] != state['manifest_sha256']
                or report['plan'] != state['plan']
                or report.get('device', {}).get('pci_bus_id') != assigned_pci_bus_id()):
            raise ValueError('recheck requires the original numerical evaluation, source, plan and physical card')
        work=folder/'additional-recheck'/profile/'direct-source';work.mkdir(parents=True,exist_ok=True)
        if state.get('status') in ('rechecking','validation_unknown') and (work/'prior-state.json').is_file():
            work=work/report_run_id()
            work.mkdir()
        if not (work/'prior-state.json').exists():save(work/'prior-state.json',state)
        state['validation_profile']=profile;validation_profile(state)
        state['requires_direct_source']=True
        state.pop('delivery_receipt',None)
        state.update(status='rechecking',deliverable=False,correctness_deliverable=False,independent_generated_deliverable=False);save(path,state)
        candidate=CandidateStore().load(state['candidate'])
        try:evidence,data=ensure(work,state,get_task_adapter(state['task']),candidate,report_path,report)
        except Exception as error:
            state.update(status='validation_unknown',error=type(error).__name__+': '+str(error));save(path,state);raise
        if not data['visible_passed']:
            status = 'counterexample_fail'
        elif report['status'] == 'numeric_fail':
            status = 'numeric_fail'
        else:
            status = 'provisional_pass' if data['passed'] else 'heldout_fail'
        state.update(independent_validation=evidence, validation_pci=data['pci'], stage='completed', status=status)
        state.setdefault('rechecks',{})[profile]={'validation':evidence,'previous_state':{'path':str(work/'prior-state.json'),'sha256':digest(work/'prior-state.json')},'new_model_calls':0}
        for key in ('delivery_receipt','error','failure_kind'):state.pop(key,None)
        state.update(deliverable=False,correctness_deliverable=False,independent_generated_deliverable=False)
        if status == 'provisional_pass':qualify(state,folder)
        save(path,state);return state


def deliver(run_id):
    """Export a verified independent model source without requiring a timing run."""
    from agent.generation_evidence import require_delivery,qualify,validation_profile
    folder=RUNS/report_run_id(run_id)
    with device_slot(folder/".generation.lock"):
        prior=read(folder/"generation.json")
        if prior.get("origin")!="model" or prior["status"]!="provisional_pass":
            raise ValueError("delivery requires a correct independent model run")
        upgrade = not prior.get("requires_direct_source")
    if upgrade:
        recheck(run_id,profile=validation_profile(prior))
    with device_slot(folder/".generation.lock"):
        state=read(folder/"generation.json")
        if state['status']!='provisional_pass':raise ValueError('delivery requires all correctness checks passed')
        from agent.generation_verified import require_on_handoff
        require_on_handoff(folder, state)
        require_delivery(state,independent=True)
        qualify(state,folder);save(folder/"generation.json",state)
        return state['delivery_receipt']


def start(task, *, replay=None, run_id=None, config_path=None):
    prepared = prepare(task, run_id=run_id, config_path=config_path, replay=replay)
    return resume(prepared["id"])


def run_bounded(task, *, budget=3, config_path=None, run_id=None, replay=None):
    """One fresh start and <=budget total requests; known failures only, never unknown replay."""
    if type(budget) is not int or not 1<=budget<=3:raise ValueError('total generation budget must be 1..3')
    prepared=prepare(task,run_id=run_id,config_path=config_path,replay=replay)
    repairable={'model_invalid','compile_fail','numeric_fail','failed','preflight_failed','counterexample_fail'}
    terminal={'report_pending','provisional_pass','model_result_unknown','planning_failed','heldout_fail','validation_unknown','rechecking'}
    def invoke(action):
        try:return action()
        except Exception:
            state=read(RUNS/prepared['id']/'generation.json')
            if state['status'] not in repairable|terminal:raise
            return state
    state=invoke(lambda:resume(prepared['id']))
    while state.get('origin')=='model' and state['status'] in repairable and state['model_calls']<budget:
        before=state['model_calls'];state=invoke(lambda:repair(prepared['id'],budget=budget))
        if state['model_calls']==before and state['status'] in repairable:raise RuntimeError('repair made no progress; inspect recorded failure, no blind redispatch')
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("start")
    run.add_argument("--task", required=True, choices=sorted(k for k,r in read_catalog().items() if "generation" in r))
    run.add_argument("--config", type=Path, default=None)
    run.add_argument("--run-id")
    run.add_argument("--replay", type=Path, help="reviewed structured response for pipeline validation")
    pending = commands.add_parser("prepare")
    pending.add_argument("--task", required=True, choices=sorted(k for k,r in read_catalog().items() if "generation" in r))
    pending.add_argument("--run-id")
    pending.add_argument("--config", type=Path, default=None)
    bounded=commands.add_parser("run",help="generate until correct or bounded terminal outcome")
    bounded.add_argument("--task",required=True,choices=sorted(k for k,r in read_catalog().items() if "generation" in r))
    bounded.add_argument("--budget",type=int,choices=(1,2,3),default=3,help="total requests including first; 1 is explicit single-call mode")
    bounded.add_argument("--config",type=Path,default=None)
    bounded.add_argument("--run-id")
    commands.add_parser("resume").add_argument("run_id")
    commands.add_parser("show").add_argument("run_id")
    commands.add_parser("repair").add_argument("run_id")
    commands.add_parser("complete-evaluation").add_argument("run_id")
    commands.add_parser("deliver").add_argument("run_id")
    recheck_command=commands.add_parser("recheck");recheck_command.add_argument("run_id");recheck_command.add_argument("--profile",choices=PROFILES[1:])
    commands.add_parser("verify-source", help="run the delivered callable on its validated device").add_argument("run_id")
    commands.add_parser("verify-shapes", help="check original source on frozen engineering shapes").add_argument("run_id")
    verified = commands.add_parser("verified-run", help="admit a prepared vLLM trial and verify engineering shapes")
    verified.add_argument("run_id")
    verified.add_argument("--budget", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.command == "verified-run":
        from agent.generation_verified import run as verified_run
        result = verified_run(args.run_id, args.budget)
        print(json.dumps(result))
        return 0 if result["status"] == "verified" else (75 if result["status"] == "deferred" else 2)
    if args.command == "verify-shapes":
        from agent.source_shape_check import verify
        path, result = verify(args.run_id)
        print(json.dumps({"report":str(path), "status":result["status"], "error":result.get("error")}))
        return 0 if result["passed"] else 2
    if args.command == "verify-source":
        from agent.generation_abi_validation import verify_source
        result = verify_source(args.run_id)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 2
    if args.command == "recheck":
        result=recheck(args.run_id,profile=args.profile);print(json.dumps(result,ensure_ascii=False,indent=2));return 0 if result["status"]=="provisional_pass" else 2
    if args.command == "deliver":
        print(json.dumps(deliver(args.run_id),indent=2));return 0
    if args.command == "complete-evaluation":
        print(json.dumps(complete_evaluation(args.run_id),indent=2));return 0
    if args.command == "show":
        from agent.generation_verified import status_view
        folder = RUNS / report_run_id(args.run_id)
        result = status_view(folder, read(folder / "generation.json"))
    elif args.command == "repair":
        result = repair(args.run_id)
    elif args.command == "run":
        result=run_bounded(args.task,budget=args.budget,config_path=args.config,run_id=args.run_id)
    elif args.command == "prepare":
        result = prepare(args.task, run_id=args.run_id, config_path=args.config)
    elif args.command == "resume":
        result = resume(args.run_id)
    else:
        result = start(args.task, replay=read(args.replay) if args.replay else None, run_id=args.run_id, config_path=args.config)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.command in ("show", "prepare") or result["status"] == "provisional_pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
