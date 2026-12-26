"""Recoverable v2 source generation with one durable request per model attempt."""
import difflib
import json
import time
from pathlib import Path

from agent.source_rounds import reported_usage
from optimization.candidates import CandidateStore, encode_unified_diff
from optimization.jobs import run_stage, publish_report, ReportPublicationError
from runner.contract import ROOT
from runner.observation import digest, evidence_path
from runner.process import save
from runner.task_registry import get_task_adapter


def read(path):
    return json.loads(Path(path).read_bytes())


def bound(ref):
    path=evidence_path(ref["path"])
    if digest(path)!=ref["sha256"]:
        raise ValueError("generation input changed")
    return path


def bound_config(state):
    ref=state['config']
    try:return bound(ref)
    except ValueError:
        # Only the historical global default may resolve to its exact archived bytes.
        # Custom configurations and every other evidence binding remain fail-closed.
        if Path(ref['path']).resolve()!=(ROOT/'configs/source_generation.json').resolve():raise
        snapshot=ROOT/'configs/generation_history'/(ref['sha256']+'.json')
        if not snapshot.is_file() or digest(snapshot)!=ref['sha256']:raise ValueError('frozen generation configuration unavailable')
        return snapshot


def require_full_report(report,state,shape_count):
    """A project baseline must bind the same source and contain every timing row."""
    if (report.get("status")!="provisional_pass"
            or report.get("source_candidate_id")!=state["candidate"]
            or report.get("source_manifest_sha256")!=state["manifest_sha256"]
            or report.get("plan")!=state["plan"]
            or report.get("timing",{}).get("status") not in ("diagnostic_measured","passed")
            or len(report.get("timing",{}).get("shapes",[]))!=shape_count):
        raise ValueError("generation requires a bound full evaluation with complete timing")


def _payload_from_prepared(prepared):
    """Extract the JSON prompt payload from either supported model transport."""
    if isinstance(prepared, dict) and isinstance(prepared.get("messages"), list):
        messages = prepared["messages"]
        if not messages or not isinstance(messages[-1], dict):
            raise ValueError("prepared chat request has no final message")
        content = messages[-1].get("content")
    elif isinstance(prepared, dict) and "input" in prepared:
        content = prepared.get("input")
        if isinstance(content, str) and content.startswith("Return JSON only.\n"):
            content = content[len("Return JSON only.\n"):]
    else:
        raise ValueError("prepared request has neither messages nor Responses input")
    if not isinstance(content, str):
        raise ValueError("prepared request payload is not text")
    try:
        return json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError("prepared request payload is not JSON") from error


def setup(folder,state):
    from agent import generation
    adapter=get_task_adapter(state["task"])
    config=read(bound_config(state))["model"]
    advisor=generation.generation_advisor(config)
    prompt=generation.context(adapter,include_contract=True,policy=config.get("generation_policy"),
                              feedback=config.get("generation_feedback"), algorithm_family=config.get("algorithm_family"))
    if config.get("generation_public_projection") is not None:
        from agent.generation_projection import context as projection_context
        prompt = projection_context(prompt, config["generation_public_projection"])
    prepared=read(folder/"prepared_request.json")
    if digest(folder/"prepared_request.json")!=state["prepared_sha256"]:
        raise ValueError("prepared request digest changed")
    # Documentation is a versioned request input. Retain its bound snapshot on resume,
    # while regenerating every task/reference/ABI/config field and comparing the request.
    from hashlib import sha256
    payload=_payload_from_prepared(prepared)
    for key in ('platform_api','shared_api_diagnostics'):
        if key in payload:
            item=payload[key]
            if sha256(item['text'].encode()).hexdigest()!=item['sha256']:
                raise ValueError('prepared request document snapshot changed')
            prompt[key]=item
    if prepared!=advisor.request_data(prompt):
        raise ValueError("prepared request differs from current context")
    if state.get('planning'):
        prompt['implementation_plan']=read(bound(state['planning']))['text']
    return adapter,advisor,prompt


def allocate(folder,state,prompt,work,*,kind="source"):
    work.mkdir(exist_ok=True)
    if (work/"request.json").exists():
        raise ValueError("unreserved generation request already exists")
    save(work/"prompt.json",prompt)
    state.setdefault("attempts",[]).append({"index":state["model_calls"]+1,"directory":str(work),
        "kind":kind,"prompt_sha256":digest(work/"prompt.json"),"status":"running","started":time.time()})
    state.update(status="running",stage="generate",attempt_directory=str(work),
                 model_calls=state["model_calls"]+1)
    for key in ("evaluation","evaluation_sha256","evaluation_id","candidate","manifest_sha256","error","failure_kind","independent_validation","validation_pci","deliverable","correctness_deliverable","independent_generated_deliverable","delivery_receipt"):
        state.pop(key,None)
    save(folder/"generation.json",state)


def repair_bundle(state,response,work, *, algorithm_family=None):
    from agent import generation
    candidate=generation.register(state["task"],response,work,algorithm_family=algorithm_family)
    parent_id=state.get("parent_candidate")
    if parent_id is None:
        return candidate
    parent=CandidateStore().load(parent_id)
    if candidate.manifest["entry"]!=parent.manifest["entry"]:
        raise ValueError("repair must keep the registered entry")
    diff=[]
    for name in sorted(parent.files.keys() | candidate.files.keys()):
        before,after=parent.files.get(name,b""),candidate.files.get(name,b"")
        if before==after:
            continue
        diff.extend(difflib.unified_diff(before.decode().splitlines(True),after.decode().splitlines(True),
                    fromfile="a/"+name if name in parent.files else "/dev/null",
                    tofile="b/"+name if name in candidate.files else "/dev/null"))
    if not diff:
        raise ValueError("duplicate repair source")
    patch=encode_unified_diff(diff)
    (work/"proposal.diff").write_bytes(patch)
    return CandidateStore().apply(state["task"],parent_id,patch)


def evaluate_once(work,state,adapter,candidate):
    from agent import generation
    def validated(path,report):
        if (report.get("source_candidate_id")!=candidate.id
                or report.get("source_manifest_sha256")!=candidate.manifest_sha256
                or report.get("task_hash")!=candidate.manifest["task_hash"]
                or report.get("plan")!=state["plan"]):
            raise generation.EvaluationBindingError("generation evaluation binding changed")
        return path,report
    def invoke(stage,*args,run_id):
        model=read(bound_config(state))["model"]
        if model.get("generation_check_only",False):
            return validated(*generation.evaluate(stage,adapter,candidate,state["plan"],run_id,check_only=True))
        return validated(*generation.evaluate(stage,adapter,candidate,state["plan"],run_id))
    def recover(run_id):
        path=ROOT/"reports/evaluations"/run_id/"report.json"
        if path.is_file():
            return validated(path,read(path))
        staged=work/"evaluation-1"/"score"/"published"/run_id/"report.json"
        if staged.is_file():
            report=read(staged)
            if (report.get("run_id")==run_id and report.get("status") not in (None,"running")
                    and report.get("execution_backend")=="isolated-device"
                    and report.get("device_packages",{}).get(candidate.id)):
                validated(staged,report)
                publish_report(staged.parent,path.parent)
                return path,report
        if state.get("status")=="report_pending":
            raise ReportPublicationError("complete staged report unavailable for this evaluation")
        return None
    return run_stage(work,"evaluation",[state["task"],candidate.id,state["plan"]],
                     invoke,maximum_attempts=1,recover=recover)


def execute(folder,state,*,defer_device=False):
    from agent import generation
    if state["status"] == "awaiting_device":
        if state["stage"] != "evaluate" or not state.get("candidate"):
            raise ValueError("invalid device checkpoint")
        candidate = CandidateStore().load(state["candidate"])
        if candidate.manifest_sha256 != state["manifest_sha256"]:
            raise ValueError("registered candidate changed")
        if defer_device:
            from agent.source_preflight import validate_sources
            try:
                validate_sources(candidate.files, candidate.manifest["entry"])
            except ValueError as error:
                state.update(status="preflight_failed", stage="register", failure_kind="register",
                             error=str(error)[:1800])
                state["attempts"][-1].update(status=state["status"], stage=state["stage"],
                                             failure_kind="register", error=state["error"])
                save(Path(state["attempt_directory"])/"preflight-recheck.json",
                     dict(candidate=candidate.id, status=state["status"], error=state["error"]))
                save(folder/"generation.json", state)
            return state
        state.update(status="running", device_resumed_at=time.time())
    if state["status"]=="report_pending" and state["stage"]!="evaluate":
        raise ValueError("pending report outside evaluation")
    if state["status"] not in ("running","awaiting_model","replay_ready","report_pending"):
        return state
    adapter,advisor,prompt=setup(folder,state)
    config=read(bound_config(state))['model']
    if config.get('generation_strategy')=='plan_then_source' and not state.get('planning'):
        from agent.generation_planning import ensure_plan
        state=ensure_plan(folder,state,prompt)
        if state['status']!='awaiting_model':return state
        adapter,advisor,prompt=setup(folder,state)
    path=folder/"generation.json"
    if state["status"]=="awaiting_model":
        allocate(folder,state,prompt,folder)
    if state["status"]=="replay_ready":
        state.update(status="running",stage="register",attempt_directory=str(folder))
        if digest(folder/"replay.json")!=state["replay_sha256"]:
            raise ValueError("prepared replay changed")
        save(folder/"normalized.json",read(folder/"replay.json"))
        save(path,state)
    work=Path(state["attempt_directory"])
    try:
        if state["stage"]=="generate":
            prompt=read(work/"prompt.json")
            current=state["attempts"][-1]
            if digest(work/"prompt.json")!=current["prompt_sha256"]:
                raise ValueError("generation prompt snapshot changed")
            if current.get('kind')=='point_patch':
                from agent.generation_contract import LocalEditAdvisor
                parent=CandidateStore().load(state['parent_candidate'])
                source=parent.files[parent.manifest['entry']].decode()
                advisor=LocalEditAdvisor(config,source)
            if current.get("kind") == "projection_fragment":
                from agent.projection_fragment import FragmentAdvisor
                parent = CandidateStore().load(state["parent_candidate"])
                advisor = FragmentAdvisor(config,parent.files[parent.manifest["entry"]].decode())
            response,usage=advisor.propose(prompt,work,advisor.config["timeout_seconds"])
            if hasattr(advisor, "patch_receipt"):
                receipt = "fragment-assembly.json" if current.get("kind") == "projection_fragment" else "point-patch-receipt.json"
                save(work/receipt,advisor.patch_receipt)
            state["usage"]=usage
            save(work/"normalized.json",response)
            state["stage"]="register"
            save(path,state)
        if state["stage"]=="register":
            response=read(work/"normalized.json")
            if (config.get("generation_policy") == "contract_source_v6"
                    or config.get("generation_repair") in ("projection_checked_v3","projection_grouped_fragment_v1","projection_grouped_schema_v1","projection_adaptive_edits_v1")):
                from agent.generation_kernel_checks import precheck
                precheck(response, work, check_tile_fill=config.get("generation_repair") == "projection_adaptive_edits_v1",
                         check_loop_bounds=config.get("generation_loop_bound_check",False),
                         strict=config.get("generation_policy") == "contract_source_v6")
            candidate=repair_bundle(state,response,work, algorithm_family=config.get("algorithm_family"))
            state.update(candidate=candidate.id,manifest_sha256=candidate.manifest_sha256,stage="evaluate")
            save(path,state)
        if state["stage"]=="evaluate":
            if defer_device:
                state.update(status="awaiting_device", device_deferred_at=time.time())
                return state
            candidate=CandidateStore().load(state["candidate"])
            if state.get("attempts") and state["attempts"][-1].get("kind") == "projection_fragment":
                from agent.projection_fragment_probe import check
                check(work,state,candidate)
            report_path,report=evaluate_once(work,state,adapter,candidate)
            state.pop("error",None)
            state.pop("failure_kind",None)
            state.update(status=report["status"],stage="completed",evaluation=str(report_path),
                         evaluation_sha256=digest(report_path),evaluation_id=report_path.parent.name,
                         evaluation_mode="correctness_only" if read(bound_config(state))["model"].get("generation_check_only",False) else "full",
                         timing_available=bool(report.get("timing",{}).get("shapes")))
            if config.get('generation_policy')=='contract_source_v6':
                from agent.generation_evidence import ensure
                evidence,data=ensure(work,state,adapter,candidate,report_path,report)
                state.update(independent_validation=evidence,validation_pci=data['pci'],deliverable=False)
                if data['visible_passed'] is False:state['status']='counterexample_fail'
                elif report['status']=='provisional_pass' and not data['passed']:state['status']='heldout_fail'

    except Exception as error:
        unknown=state["stage"]=="generate" and (work/"request.json").exists() and not (work/"response.json").exists()
        from agent.generation_failure import classify_failure
        failure_class=classify_failure(error, stage=state["stage"], unknown_response=unknown)
        # Keep the historical recoverable `failed` status for source/model
        # errors.  The new failure_kind carries the finer taxonomy used by the
        # diverse-family controller.  Infrastructure failures remain terminal
        # and are intentionally visible as their own status.
        failure_status = ("failed" if failure_class in {"candidate_invalid", "model_response_invalid", "pipeline_failed"}
                          else failure_class)
        if isinstance(error, ReportPublicationError) and state["stage"]=="evaluate":
            failure_class="infrastructure_blocked"
            failure_status="report_pending"
        if isinstance(error, generation.EvaluationBindingError) or (state.get('requires_direct_source') and state['stage']=='completed'):
            failure_class="validation_unknown"
            failure_status="validation_unknown"
        state.update(status=failure_status,
                     failure_kind=failure_class,
                     error=type(error).__name__+": "+str(error)[:1800])
        if state["stage"]=="register" and not (work/"preflight.json").exists():
            save(work/"preflight.json",{"status":"failed","error":state["error"],"task_hash":adapter.contract_descriptor()["task_hash"]})
        raise
    finally:
        if state.get("attempts"):
            attempt=state["attempts"][-1]
            attempt.update(status=state["status"],stage=state["stage"],
                           seconds=max(0,time.time()-attempt["started"]),
                           usage=reported_usage(work/"response.json") if (work/"response.json").exists() else {})
            for filename,field in (("request.json","request_sha256"),("response.json","response_sha256")):
                if (work/filename).exists():
                    attempt[field]=digest(work/filename)
            if state.get("evaluation"):
                attempt["evaluation"]={"path":state["evaluation"],"sha256":state["evaluation_sha256"]}
            if state.get("candidate"):
                attempt["candidate"]=state["candidate"]
            if state.get("independent_validation"):attempt["independent_validation"]=state["independent_validation"]
            if not state.get("error"):
                attempt.pop("error",None)
                attempt.pop("failure_kind",None)
            if state.get("error"):
                attempt["error"]=state["error"]
                attempt["failure_kind"]=state.get("failure_kind")
        if state.get('status')=='provisional_pass' and config.get('generation_policy')=='contract_source_v6':
            from agent.generation_evidence import qualify
            try:
                qualify(state,folder)
            except Exception as exc:
                state.update(status="validation_unknown", deliverable=False, correctness_deliverable=False,
                             independent_generated_deliverable=False, error=str(exc))
                if state.get("attempts"):
                    state["attempts"][-1].update(status=state["status"], error=str(exc))
                save(path,state)
                raise
        save(path,state)
    return state


def repair(folder,state,budget,*,defer_device=False):
    if state["status"] == "awaiting_device":
        return state
    if state["status"] in ("report_pending","provisional_pass","model_result_unknown","planning_failed","heldout_fail","validation_unknown","rechecking") or state["model_calls"]>=budget:
        return state
    if state["status"]=="running":
        if defer_device:
            return state
        return execute(folder,state)
    if state.get("origin")!="model" or not state["model_calls"]:
        raise ValueError("repair requires a dispatched model run")
    previous=evidence_path(state["attempt_directory"])
    if not (previous/"response.json").exists():
        raise RuntimeError("prior model result unknown; no automatic redispatch")
    _,_,prompt=setup(folder,state)
    parent_id=state.get("candidate") or state.get("parent_candidate")
    parent=CandidateStore().load(parent_id) if parent_id else None
    feedback={"stage":state["stage"],"status":state["status"],"error":state.get("error"),
              "prior_files":{k:v.decode() for k,v in parent.files.items()} if parent else {},
              "instruction":"Return a complete corrected module preserving the numerical contract and output interface."}
    if (previous/"normalized.json").exists():
        response=read(previous/"normalized.json")
        feedback["prior_files"]={v["path"]:v["content"] for v in response.get("files",[]) if isinstance(v,dict) and "path" in v and "content" in v}
    if state.get("evaluation"):
        result=read(bound({"path":state["evaluation"],"sha256":state["evaluation_sha256"]}))
        feedback["failures"]=[r for r in result.get("correctness",{}).get("cases",[]) if r["status"]!="provisional_pass"][:3]
    feedback["compiler_diagnostics"]=[]
    for proof in previous.glob("evaluation-*/semantic.json"):
        feedback["numeric_witnesses"]=read(proof)
    try:
        raw=read(previous/"response.json")
    except (ValueError,UnicodeDecodeError):
        raw={}
    choices=raw.get("choices") if isinstance(raw,dict) else None
    last=choices[0] if isinstance(choices,list) and choices and isinstance(choices[0],dict) else {}
    message=last.get("message",{})
    text=message.get("content") if isinstance(message,dict) else None
    feedback["response_diagnostic"]={"finish_reason":last.get("finish_reason"),
        "usage":reported_usage(previous/"response.json"),
        "final_text_tail":text[-1800:] if isinstance(text,str) else None}
    if last.get("finish_reason")=="length":
        feedback["instruction"]=("The last response exhausted its output budget. Return only a compact, complete Python module, "
            "without discussion or repeated analysis in final text. Preserve the numerical contract and finish every function.")
    config=read(bound_config(state))["model"]
    if config.get("generation_policy") in ("complete_module_v3","complete_module_v4_json","complete_module_v5_lines","contract_source_v6"):
        from agent.generation_feedback import add_feedback
        feedback=add_feedback(feedback,state,previous)
        if config.get("generation_policy")=="complete_module_v4_json":
            feedback["response_format"]="Return exactly {source: full Python module}, JSON only; source ends # END_GENERATED_MODULE."
            feedback["instruction"]=feedback["instruction"].replace("Final channel contains only Python", "The source field contains only Python").replace("Return only one complete Python module", "The source field must contain one complete Python module")
        if config.get("generation_policy")=="complete_module_v5_lines":
            feedback["response_format"]="Return exactly {source_lines: [each full Python line preserving leading indentation]}, no omitted code; last line # END_GENERATED_MODULE."
            feedback["instruction"]=feedback["instruction"].replace("Final channel contains only Python", "The source_lines array contains only Python source lines").replace("Return only one complete Python module", "The source_lines array must encode one complete Python module")
    else:
        from agent.generation_feedback import compiler_excerpt, compiler_messages
        for log in sorted(previous.glob("evaluation-*/compile/process.log")):
            excerpt=compiler_excerpt(compiler_messages(log))
            if excerpt:
                feedback["compiler_diagnostics"].append(excerpt)
    mode='source'
    if config.get('generation_policy')=='contract_source_v6':
        from agent.generation_diagnostics import augment
        feedback=augment(feedback,state,previous)
        strategy=config.get('generation_repair')
        if strategy in ("projection_checked_v3","projection_grouped_fragment_v1","projection_grouped_schema_v1","projection_adaptive_edits_v1"):
            from agent.generation_joint_projection import repair_context
            settings = read(bound_config(state))
            if strategy in ("projection_grouped_fragment_v1","projection_grouped_schema_v1","projection_adaptive_edits_v1"):
                from agent.projection_fragment import select_parent
                selection = select_parent(state,settings)
                if selection is None:
                    strategy = "projection_checked_v3"
                else:
                    parent, settings = selection
            repair_context(feedback, state, parent, settings, previous)
            if config.get("generation_repair") == "projection_adaptive_edits_v1" and strategy == "projection_checked_v3" and parent is not None:
                feedback["local_edit_guidance"] = (
                    "Patch the enclosing layout you actually wrote. If the reduction already runs inside "
                    "one guarded hardware lane, use its existing scalar accumulator, row and column. "
                    "Group the K tiles with serial loops and one reusable FP32 partial per group. "
                    "Keep the working short path and the FP16 rounding boundaries. Define shape decisions "
                    "in the host build when possible. Do not add a second parallel lane loop around a scalar. "
                    "Write all exact old/new spans yourself.")

        if strategy in ("projection_geometry_v1", "projection_geometry_local_v2"):
            from agent.generation_diagnostics import add_geometry_observation
            add_geometry_observation(feedback, state, config)
        if strategy=="projection_local_v1" and feedback.get("visible_counterexample",{}).get("kind")=="public_projection":
            from agent.generation_projection import protocol
            spec=protocol(config["generation_public_projection"],state["task"])
            feedback["repair_observation"]={
                "public_shapes":[r["shape"] for r in spec["cases"]],
                "measurement":"Both full GEMM traces used GSU4 depth 16. Four independent FP32 sums over interleaved 16-wide K tiles matched 193/193 public FP32 values per shape under some final merge permutation.",
                "scope":"Your own source passes the eight shorter development shapes. Preserve its existing accumulator, mapping and postprocessing there. For similarly skinny, very long reductions, adapt only the reduction order. Keep each partial in FP32 until the final combine. Keep your current scalar per-output mapping. Cover arbitrary K tails. No matrix intrinsic or new library call is needed."
            }
        edit_first = state["model_calls"] == 1 and strategy in (
            "localized_v1", "projection_local_v1", "projection_geometry_v1", "projection_geometry_local_v2")
        edit_numeric = (strategy == "projection_geometry_local_v2"
                        and state["status"] == "counterexample_fail"
                        and "reduction" in feedback.get("repair_observation", {}))
        if edit_numeric:
            feedback["edit_scope"] = ("Your current source compiled and passed the shorter development cases. "
                "Keep its working output mapping where possible. Change the numerical reduction using your own "
                "local edits. A single multidimensional T.Parallel is supported; a nested T.Parallel separated "
                "from its enclosing parallel loop by an if statement triggered a compiler rejection.")
        checked_edit = strategy == "projection_checked_v3" and parent is not None
        if strategy in ("projection_grouped_fragment_v1","projection_grouped_schema_v1","projection_adaptive_edits_v1") and "repair_observation" in feedback:
            from agent.projection_fragment import repair_payload
            prompt = repair_payload(prompt,feedback,parent.files[parent.manifest["entry"]].decode(),previous)
            mode = "projection_fragment"
        elif (edit_first or edit_numeric or checked_edit) and parent is not None and len(parent.files)==1:
            from hashlib import sha256
            entry=parent.manifest['entry'];source=parent.files[entry].decode()
            feedback['prior_files']={entry:source}
            feedback['repair_contract']={'mode':'point_patch','parent_source_sha256':sha256(source.encode()).hexdigest(),'max_edits':4,'application':'unique nonoverlapping original spans, rebuild entire module and rerun all checks'}
            feedback['instruction']='Return only the hash-bound local edit JSON described in the system instruction.'
            mode='point_patch'
        elif last.get("finish_reason") == "length":
            diagnostic = feedback["response_diagnostic"]
            diagnostic.pop("final_text_tail", None)
            diagnostic["final_text_chars"] = len(text) if isinstance(text, str) else 0
            feedback["instruction"] = (
                "Your previous response exhausted its output budget. Start a fresh complete Python module "
                "with imports, define build once, and end after its implementation. "
                "Keep all planning and discussion in the thinking channel. "
                "Preserve the numerical contract and use your own kernel."
            )
        else:
            feedback['instruction']='Return only a compact complete original Python module fixing the same feedback. No prose/Markdown or reference/library fallback. End comment optional; all code and numerical boundaries required.'
    if mode != "projection_fragment":
        prompt["previous_result"]=feedback
    state["parent_candidate"]=parent.id if parent else None
    work=folder/("repair-"+str(state["model_calls"]))
    work.mkdir(exist_ok=True)
    save(work/"parent_state.json",state)
    allocate(folder,state,prompt,work,kind=mode)
    try:
        if defer_device:
            return execute(folder,state,defer_device=True)
        return execute(folder,state)
    except Exception:
        return read(folder/"generation.json")
