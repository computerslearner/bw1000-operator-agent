"""Explicit logical forks of one physical first response, never a fresh model sample."""
import copy,json
from pathlib import Path
from agent import generation
from agent.generation_flow import bound
from runner.contract import report_run_id
from runner.observation import digest, evidence_path
from runner.process import save

def archived_first(source, current):
    """Recover a completed numerical first draft from its original repair checkpoint."""
    from agent.generation_evidence import model_lineage
    snapshot = source / "repair-1" / "parent_state.json"
    first = json.loads(snapshot.read_bytes())
    attempts = first.get("attempts", [])
    if (len(attempts) != 1 or current.get("attempts", [])[:1] != attempts
            or first.get("id") != source.name or current.get("id") != source.name
            or any(first.get(k) != current.get(k) for k in ("task","plan","origin","config","prepared_sha256"))
            or evidence_path(first["attempt_directory"]) != source or evidence_path(attempts[0]["directory"]) != source
            or first.get("status") not in ("numeric_fail","counterexample_fail") or attempts[0]["status"] != first["status"]
            or first.get("candidate") != attempts[0]["candidate"] or first.get("parent_candidate") != first["candidate"]
            or first.get("independent_validation") != attempts[0].get("independent_validation")):
        raise ValueError("archived first attempt differs from original run")
    attempt = attempts[0]
    for name, expected in (("prompt.json", attempt["prompt_sha256"]), ("request.json", attempt["request_sha256"]),
                           ("response.json", attempt["response_sha256"]), ("prepared_request.json", first["prepared_sha256"])):
        if digest(source / name) != expected:
            raise ValueError("archived physical first attempt changed")
    if json.loads((source / "request.json").read_bytes()) != json.loads((source / "prepared_request.json").read_bytes()):
        raise ValueError("archived dispatched request differs from prepared request")
    evaluation = bound(attempt["evaluation"])
    result = json.loads(evaluation.read_bytes())
    public_failure = first["status"] == "counterexample_fail"
    expected_status = "provisional_pass" if public_failure else "numeric_fail"
    if (evaluation != evidence_path(first["evaluation"]) or first["evaluation_sha256"] != attempt["evaluation"]["sha256"]
            or result["status"] != expected_status or result["source_candidate_id"] != first["candidate"]
            or result["source_manifest_sha256"] != first["manifest_sha256"] or result["plan"] != first["plan"]):
        raise ValueError("archived first evaluation differs")
    validation = json.loads(bound(first["independent_validation"]).read_bytes())
    if validation["candidate"] != first["candidate"] or validation["pci"] != first["validation_pci"]:
        raise ValueError("archived first device or source differs")
    if public_failure:
        from agent.generation_evidence import checked, read
        from agent.generation_projection import observation, protocol, verdict
        config = read(checked(first["config"]))
        option = config["model"]["generation_public_projection"]
        if config.get("joint_projection") is None:
            spec = protocol(option, first["task"])
        else:
            from agent import generation_joint_projection as joint
            from optimization.candidates import CandidateStore
            joint.verify(validation["references"]["public_projection"], first,
                         CandidateStore().load(first["candidate"]), config["joint_projection"],
                         option, require_pass=False)
            spec = joint.specification(config["joint_projection"], first["task"], option)
        test = read(checked(validation["references"]["public_projection"]))
        raw = observation(checked(test["log"]))
        if (validation.get("visible_passed") is not False or test["passed"] is not False
                or test["candidate"] != first["candidate"] or test["manifest"] != first["manifest_sha256"]
                or test["plan"] != first["plan"] or test["pci"] != first["validation_pci"]
                or raw != {"pci":test["pci"], "rows":test["rows"]} or verdict(raw["rows"], spec)):
            raise ValueError("archived first lacks a bound public projection failure")
    model_lineage(first)
    return snapshot, first


def fork(first_id,config_path,run_id=None,*,archived_numeric_first=False):
 source=generation.RUNS/report_run_id(first_id);original=source/'generation.json';state=json.loads(original.read_bytes())
 if archived_numeric_first:
  original,state=archived_first(source,state)
 if state['origin']!='model' or state['model_calls']!=1 or state['status'] in ('running','awaiting_model'):raise ValueError('fork requires one completed physical first attempt')
 config_path=Path(config_path).resolve();config=json.loads(config_path.read_bytes())['model'];old=json.loads(bound(state['config']).read_bytes())['model']
 if {k:v for k,v in old.items() if k!='generation_repair'}!={k:v for k,v in config.items() if k!='generation_repair'}:raise ValueError('shared first branches may change only repair strategy')
 prepared=json.loads((source/'prepared_request.json').read_bytes());prompt=json.loads((source/'prompt.json').read_bytes())
 if generation.generation_advisor(config).request_data(prompt)!=prepared:raise ValueError('fork initial model request differs')
 target=generation.RUNS/report_run_id(run_id);target.mkdir(parents=True,exist_ok=False)
 for name in ('prepared_request.json','prompt.json'):(target/name).write_bytes((source/name).read_bytes())
 (target/'shared-first-state.json').write_bytes(original.read_bytes());result=copy.deepcopy(state);result.update(id=target.name,config={'path':str(config_path),'sha256':digest(config_path)})
 first=state['attempts'][0];result['shared_first']={'run_id':first_id,'state_snapshot':{'path':str(target/'shared-first-state.json'),'sha256':digest(target/'shared-first-state.json')},'request_sha256':first.get('request_sha256'),'response_sha256':first.get('response_sha256'),'logical_inherited_calls':1,'new_physical_calls':0}
 if archived_numeric_first:
  result['requires_direct_source']=True
  result['shared_first']['archived_state']={'path':str(original),'sha256':digest(original)}
 save(target/'generation.json',result);return result


def fork_truncated_repair(run_id, target_id=None):
    """Repeat the rewrite after two known physical attempts, keeping their recorded identities."""
    from agent.generation_evidence import checked, model_lineage, read, ref

    source = generation.RUNS / report_run_id(run_id)
    current = read(source / "generation.json")
    checkpoint = source / "repair-2/parent_state.json"
    state = read(checkpoint)
    work = source / "repair-1"
    parent_path = work / "parent_state.json"
    parent = read(parent_path)
    attempts = state["attempts"]
    header = ("id", "task", "plan", "origin", "config", "prepared_sha256", "requires_direct_source")
    if (state["id"] != source.name or state["origin"] != "model" or state["model_calls"] != 2
            or len(attempts) != 2 or attempts != current["attempts"][:2] or parent["attempts"] != attempts[:1]
            or any(state.get(k) != current.get(k) or state.get(k) != parent.get(k) for k in header)
            or state["stage"] != "generate" or state["status"] != "failed" or state.get("candidate")
            or parent["candidate"] != state["parent_candidate"] or not state["requires_direct_source"]
            or attempts[-1]["kind"] != "point_patch" or attempts[-1]["status"] != "failed"
            or evidence_path(state["attempt_directory"]) != work or evidence_path(attempts[-1]["directory"]) != work):
        raise ValueError("expected an unchanged two-attempt checkpoint with an unapplied point edit")
    proof = read(work / "request-state.json")
    for name, key in (("request.json", "request_sha256"), ("response.json", "response_sha256")):
        if proof.get(key) != attempts[-1][key] or digest(work / name) != attempts[-1][key]:
            raise ValueError("truncated edit physical receipt changed")
    if proof["status"] != "invalid_response" or read(work / "response.json")["choices"][0]["finish_reason"] != "length":
        raise ValueError("only a confirmed length-truncated edit can be shared")
    if digest(work / "prompt.json") != attempts[-1]["prompt_sha256"]:
        raise ValueError("point edit prompt changed")
    model_lineage(parent)
    cfg = read(checked(state["config"]))["model"]
    prepared = source / "prepared_request.json"
    if (digest(prepared) != state["prepared_sha256"]
            or generation.generation_advisor(cfg).request_data(read(source / "prompt.json")) != read(prepared)):
        raise ValueError("initial request changed")
    target = generation.RUNS / report_run_id(target_id)
    target.mkdir(exist_ok=False)
    for name in ("prepared_request.json", "prompt.json"):
        (target / name).write_bytes((source / name).read_bytes())
    state.update(id=target.name, shared_checkpoint={
        "run_id": source.name, "state": ref(checkpoint), "edit_parent": ref(parent_path),
        "inherited_calls": 2, "new_calls_at_fork": 0})
    save(target / "generation.json", state)
    return state
