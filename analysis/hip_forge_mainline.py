"""Named hardware trajectories only. Reconcile original calls, budgets, bindings and timing pairs."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from agent.hip_forge_arms import read_step
from agent.hip_forge_generation import digest
from agent.hip_forge_protocol import allowances, cohort, stem, within_budget
from agent.hip_forge_roles import choices, verify_binding
from agent.hip_forge_runtime import read, require, restore, sha
from agent.hip_forge_usage import COMPLETION_CAP, REASONING_CAP, TokenAccount, request_thinking, split_usage
from analysis.hip_forge_evidence import call_times, device, verify_measurement
from analysis.hip_forge_panel import ratio, shape_metrics
from analysis.hip_forge_pilot import outcome, unfinished
from optimization.candidates import CandidateStore
from optimization.hip_forge_gates import LABELS
from optimization.hip_geometry_routing import verify_routes


def message(req):
    system, user = (v["content"] for v in req["messages"])
    if req.get("response_format",{}).get("json_schema"):
        spec = req["response_format"]["json_schema"]["schema"]
    else:
        system, text = system.rsplit("\nReturn one JSON object following this schema:\n",1)
        spec = json.loads(text)
    return system, json.loads(user), spec


def account(folder,ctx,count):
    total = TokenAccount()
    total.init_tokens(ctx["thinking"])
    requests = 0
    arm = ctx.get("arm")
    profile = None
    if ctx.get("model_profile"):
        from agent.hip_forge_model import registered
        profile = registered(ctx["model_profile"])
        require(ctx["profile_hash"] == digest(vars(profile)), "model profile drift")
    for file in folder.rglob("request-state.json"):
        state = read(file)
        q, a = file.with_name("request.json"),file.with_name("response.json")
        require(sha(q) == state["request_sha256"] and sha(a) == state["response_sha256"],"invalid request binding")
        req, res = read(q),read(a)
        raw = res["usage"]
        role = state["role"]
        cap = state["max_completion_tokens"]
        system, payload, schema = message(req)
        active = request_thinking(ctx["thinking"],role,schema,payload)
        reserve = state.get("generation_plan")
        reason_cap = REASONING_CAP
        if reserve is not None:
            from agent.hip_forge_usage import generation_reserve
            initial = file.parent.name=="proposal-0" and file.parent.parent.name=="chain-0"
            require(ctx["thinking"]=="selective" and role in ("gen_coder","gen_debugger")
                    and not arm and (not profile or profile.thinking_channel in ("vllm","dashscope"))
                    and 0<=reserve["elapsed"]<=reserve["seconds"]
                    and reserve==generation_reserve(reserve["seconds"],reserve["elapsed"],initial)
                    and reserve["reasoning_cap"]>=512, "incorrect generation reserve")
            reason_cap = reserve["reasoning_cap"]
        if "thinking_policy" in state and active == "on":
            require(cap == COMPLETION_CAP and (profile and profile.thinking_channel != "vllm"
                    or req.get("thinking_token_budget") == reason_cap), "thinking budget drift")
        require(res["model"] == req["model"] == state["model"] == ctx["model"]
                and state.get("thinking_policy",state["thinking"]) == ctx["thinking"]
                and state["thinking"] == active and 0 < cap <= COMPLETION_CAP
                and res["choices"][0]["finish_reason"] == state["finish_reason"]
                and all(raw[k] == state[k] for k in ("prompt_tokens","completion_tokens"))
                and all(state[k] == v for k,v in split_usage(raw).items()),"usage mismatch")
        if profile:
            expected = profile.request(role,system,payload,schema,seed=ctx["seed"],temperature=0.2,
                                       max_tokens=cap,thinking=active)
            if reserve is not None:
                field = "thinking_budget" if profile.thinking_channel=="dashscope" else "thinking_token_budget"
                expected[field] = reason_cap
            require(req == expected and state["base_url"] == profile.base_url.rstrip("/"),"provider mismatch")
        else:
            require(req["seed"] == ctx["seed"] and req["max_completion_tokens"] == cap
                    and req["chat_template_kwargs"]["enable_thinking"] == (active == "on"),"mode mismatch")
        if arm:
            call = read(file.with_name("call.json"))
            name = file.parent.name
            expected = ("format" if name == "format" else "single_agent" if arm == "S" else
                        "fixed_judge" if name == "planner" and arm == "F" else
                        "judge" if name == "judge-0" and arm != "F" else
                        "coder" if name == "code-0" else "debugger" if name.startswith("code-") else None)
            require(role == call["role"] == expected and call["payload"] == digest(payload)
                    and call["prompt"] == digest(system) and call["schema"] == digest(schema), "role or payload drift")
            if arm=="K" and name.startswith("code-"):
                branches = schema.get("anyOf",[schema])
                require(branches and all(b["properties"]["action"]["enum"]==["instantiate_skeleton"]
                                         for b in branches),"K source override")
        total.charge(state)
        requests += 1
    usage = dict(total.token_snapshot(),requests=requests,tokens=total.tokens,unknown_usage=total.unknown)
    if arm:
        windows = sum(len(read(p)["ids"])*sum((p.parent/(k+".json")).is_file() for k in LABELS)
                      for p in folder.rglob("pair.json"))
        usage.update(shape_windows=windows,builds=count*len(list(folder.rglob("eval_receipt.json")))+2*windows)
    return usage


def ledger(folder, ctx, run, expected, count):
    cost = account(folder,ctx,count)
    if not ctx.get("arm"):
        for f in folder.rglob("request-state.json"):
            plan = read(f).get("generation_plan")
            if plan is not None:
                require(plan["seconds"] == expected["seconds"] and plan["elapsed"] <= run["elapsed"]+.001,
                        "unbound generation reserve")
    require(run["limits"] == expected and all(run["usage"][k] == v for k,v in cost.items())
            and run["within_budget"] == within_budget(expected,run["usage"],run["elapsed"]), "cost ledger drift")
    return cost


def comparison(a,b):
    if any(r.get("status")!="passed" or r.get("origin")!="C0" or not r.get("comparable",True) for r in (a,b)):
        return None
    if any(a[k]!=b[k] for k in ("anchor","initial","task","index","commit","pci")):
        return None
    return ratio(b["full_call_us"],a["full_call_us"])


def joined_panel(root,task,index,arms):
    rows = []
    for arm,mode in arms:
        path = root/"observations/q07"/(stem(task,index)+arm+"-"+mode)
        if not (path/"result.json").exists():
            info = unfinished(path,cohort()["tasks"].get(task,{}).get("card"))
            rows.append(dict(task=task,index=index,arm=arm,thinking=mode,**info))
            continue
        result = audit(path)
        require((result["task"],result["index"],result["arm"],result["thinking"])==(task,index,arm,mode),
                "misplaced row")
        rows.append(result)
    return rows


def parsed(path):
    from agent.hip_forge_model import extract
    if (path/"format/response.json").exists():
        path = path/"format"
    req = read(path/"request.json")
    choice = read(path/"response.json")["choices"][0]
    return extract(choice["message"], message(req)[2],
                   strict=req.get("response_format",{}).get("type")=="json_schema")


def verify_fixed(out, plan, portfolio, bounds):
    from agent.hip_forge_arms import hardware_schedule
    offer = read(out/"round-01/offer.json")
    rounds = bounds["search"]["rounds"]
    payload, prompt, spec, entries = hardware_schedule(portfolio,offer,rounds)
    wire = message(read(out/"planner/request.json"))
    require(digest(wire)==digest([prompt,payload,spec]) and len(plan["steps"])==rounds,
            "changed fixed planning view")
    raw = parsed(out/"planner")
    for n,step in enumerate(plan["steps"],1):
        selected = entries[raw[f"step_{n:02d}"]]
        require(all(step[k]==v for k,v in selected.items()) and step["hypothesis"]==raw[f"hypothesis_{n:02d}"]
                and step["stage"]==(1 if n<=len(offer["groups"]) else 2), "fixed plan differs from model")


def audit(out, *, pilot=False):
    from agent.hip_forge_checkpoint import verify_record
    from analysis.hip_forge_search_audit import verify_pair, stall_counts
    run = read(out/"result.json")
    ctx, s = run["context"],run["initial"]
    key,arm,i = ctx["task_key"],ctx["arm"],ctx["index"]
    root = out.parents[2]
    cfg = cohort()
    place = cfg["tasks"][key]
    mode = ctx.get("origin_thinking","off" if pilot else ctx["thinking"])
    prefix = stem(key,i)
    expected = ("HW" + ("-on" if ctx["thinking"]=="on" else "")) if pilot else arm+"-"+ctx["thinking"]
    require(ctx==read(out/"context.json") and ctx["planner"]=="hw_bottleneck"
            and ctx["cohort"]==digest(cfg) and ctx["pci"]==place["pci"]
            and arm in (("M2",) if pilot else ("M","K","F","S"))
            and out==root/"observations/q07"/(prefix+expected)
            and ctx["commit"]==read(root/"deployment.json")["commit"],"wrong run identity")
    device(out/"device-selection.json",place)
    provenance = read(out/"provenance.json")
    origin = root/"observations/q07"/(prefix+("origin-"+mode if mode!="off" else "origin"))
    pinned = ctx.get("paired_origin_sha256")
    if pinned is not None:
        origin = Path(provenance["path"]).resolve(strict=True)
        require(pilot and ctx["thinking"]=="off" and not provenance["identical_deployment"]
                and origin.parents[2].parent==root.parent and origin.parents[2]!=root
                and origin==origin.parents[2]/"observations/q07"/(prefix+"origin")
                and sha(origin/"result.json")==pinned and sha(origin/"C0.json")==provenance["source_hash"],
                "changed developer comparison")
    start = read(origin/"result.json")
    seal = verify_record(out,run,"search")
    require(verify_record(origin,start,"generation")==seal, "different checkpoint D origins")
    first, initial = start["context"],start["initial"]
    device(origin/"device-selection.json",place)
    require(provenance["path"]==str(origin) and provenance["snapshot_id"]==initial["snapshot_id"]
            and first["thinking"]==mode and first==read(origin/"context.json") and initial==read(origin/"origin.json")
            and all(ctx.get(k)==first.get(k) for k in ("task_key","task_hash","pci","seed","index","cohort",
                    "shape_set_sha256","model","profile_hash"))
            and first["commit"] == (read(origin.parents[2]/"deployment.json")["commit"] if pinned else ctx["commit"])
            and initial["origin"]==s["origin"]
            and bool(initial["autonomous"])==(s["origin"]=="C0"),"unpaired initial draw")
    def reopen(path):
        return restore(path,CandidateStore(root/"repo/results/source_candidates"),context=ctx,
                       read_only=True,allow_assisted=s["origin"]=="B")
    marker = out/"start.json"
    current,b = reopen(marker)
    require(b==s["baseline"] and s["ledger"]==run["usage"],"wrong baseline or cost")
    raw0 = verify_measurement(b,current)
    if pinned:
        from agent.hip_forge_runtime import portable_inputs, check_repeat
        original = initial["initial_receipt"]
        old, reload = (read(side["report"]) for side in (original, initial["reload"]))
        require(initial["autonomous"] and original["candidate_id"]==b["candidate_id"]
                and all(sha(side["report"])==side["report_sha256"] for side in (original,initial["reload"]))
                and portable_inputs(old["inputs"])==portable_inputs(raw0["inputs"])
                and verify_routes(current,old)==verify_routes(current,raw0), "unmatched developer C0")
        check_repeat(old,reload)
    else:
        require(b==initial["initial_receipt"], "changed initial receipt")
        verify_measurement(initial["reload"],current,previous=raw0,timed=False)
    bounds = allowances(cfg,key,mainline=not pilot)
    cost0 = ledger(origin,first,start,bounds["generation"],len(b["wall"]))
    cost = ledger(out,ctx,run,bounds["search"],len(b["wall"]))
    offers, batches, seen = [], {}, set()
    stamp = s["plan_hash"]
    require((arm=="F")==(stamp is not None), "fixed schedule identity")
    if arm=="F":
        plan = read(out/"fixed-plan.json")
        verify_fixed(out,plan,current,bounds)
        require(digest(plan)==stamp and plan["context"]==ctx and plan["anchor"]==b["candidate_id"]
                and plan["input"]==digest(message(read(out/"planner/request.json"))[1]),"changed fixed schedule")
    for n,item in enumerate(s["rounds"],1):
        step = out/f"round-{n:02d}"
        device(step/"device-selection.json",place)
        offer = read(step/"offer.json")
        offers.append(offer)
        require(item==read(step/"settled.json") and item["round"]==n and item["parent_id"]==b["candidate_id"]
                and offer["route"]==digest(current.to_summary_dict()) and offer["parent_bundle"]==b["candidate_id"],
                "stale round or route")
        if (step/"batch.json").exists():
            batch = read(step/"batch.json")
            require(batch["evidence"]==digest(message(read(step/"judge-0/request.json"))[1])
                    and batch["turn"]==n and arm!="F","foreign planning input")
            batches[digest(batch)] = batch
        if arm=="F":
            frozen = read_step(out/"fixed-plan.json",stamp,ctx,n,choices(offer["groups"]))
            require(frozen==(read(step/"decision.json") if (step/"decision.json").exists() else None),
                    "changed fixed step")
        if (step/"binding.json").exists():
            lock,dec = read(step/"binding.json"),read(step/"decision.json")
            verify_binding(lock,context=ctx,current=current,receipt=b,offer=offer,decision=dec,turn=n)
            require(item["target"]==lock["regime"] and item["mechanism"]==lock["mechanism"]
                    and (arm!="K" or item["action"] in ("instantiate_skeleton","split")),"unauthorized action")
            if arm!="F":
                require(any(all(dec[k]==row[k] for k in ("choice","strategy","bottleneck","hypothesis"))
                            for row in batches[dec["batch"]]["steps"]), "outside planned batch")
            for j,attempt in enumerate(item["attempts"]):
                path = step/f"code-{j}"
                payload = message(read(path/"request.json"))[1]
                require(payload["ticket"]==attempt["ticket"] and payload["binding"]["identity"]==digest(lock)[:16],
                        "stale code request")
                if not pilot:
                    reply = parsed(path)
                    require(digest(reply)==attempt["response"] and reply["ticket"]==payload["ticket"]
                            and reply["action"]==item["action"], "code reply drift")
                    if arm=="K" and (path/"variant.json").is_file():
                        from agent.hip_forge_actions import materialize_action
                        from agent.hip_forge_roles import proposal_memory
                        from agent.hip_forge_search import hw_route_request,decode_proposal
                        rid = item["target"]
                        tried = proposal_memory(current,s["rounds"][:n-1],[rid],m2=True)["tried_knobs_by_target"][rid]
                        rejected = [{k:v for k,v in a["proposal"]["knobs"].items()} for a in item["attempts"][:j]]
                        _,options = hw_route_request(current,lock,offer["groups"][rid],dec,tried,rejected,
                                                     attempt["ticket"],j,True)
                        v,_ = materialize_action(current,lock,decode_proposal(reply,options),tag=attempt["ticket"],
                                                 arm="K",attempt=j)
                        require(digest(v.to_dict())==digest(read(path/"variant.json")), "K non-catalog source")
                if arm=="F":
                    from agent.hip_forge_arms import fixed_profile
                    from agent.hip_forge_roles import _decision_profile
                    from optimization.hip_geometry_routing import group_shapes
                    rid = item["target"]
                    projected = fixed_profile(offers[0]["groups"][rid],group_shapes(current)[rid])
                    require(not payload["peers"] and not payload["recent"] and
                            digest(payload["bottleneck_profile"])==digest(_decision_profile(projected)),
                            "fixed arm read feedback")
        if item.get("challenge"):
            trial = Path(item["challenge"])
            require(trial.resolve().is_relative_to(step.resolve()),"foreign challenge")
            result = read(trial/"outcome.json")
            require(result["parent_id"]==b["candidate_id"] and result["promote"]==item["promote"]
                    and result["reasons"]==item["reasons"],"changed verdict")
            if item["promote"]:
                marker = trial/"confirmed.json"
                current,b = reopen(marker)
                require(b["candidate_id"]==result["candidate"]["candidate_id"],"foreign promotion")
        require(str(marker)==item["checkpoint"] and b["candidate_id"]==item["selected"],"unconfirmed change")
    for pair in out.rglob("pair.json"):
        spec = read(pair)
        name = pair.parent.name
        if name=="final-vs-origin":
            left,right = s["baseline"],s["final"]
            verdict = s["terminal"]["pair"]
        else:
            trial = read(pair.parent.parent/"outcome.json")
            branch = "unchanged" if name=="vs-unchanged" else "parent" if name.startswith("vs-parent") else "anchor"
            left,right = spec["left"],trial["reload" if branch=="unchanged" else "candidate"]
            require(left==s["baseline"] if branch=="anchor" else left["candidate_id"]==trial["parent_id"],
                    "wrong pair reference")
            verdict = trial.get(name+"_first",trial[branch+"_pair"])
        require(verify_pair(pair.parent,left,right,spec["ids"],place,seen)==verdict,"changed windows")
    last = s["final"]
    raw = verify_measurement(last,current,previous=read(b["report"]))
    require(last==read(out/"final/verified.json") and last["candidate_id"]==b["candidate_id"]
            and str(marker)==s["selected"] and verify_routes(current,raw)==verify_routes(current,read(b["report"]))
            and s["terminal"]==read(out/"final-guard.json")
            and s["release"]==s["terminal"]["state"].startswith("verified"),"terminal identity mismatch")
    terminal = out/f"round-{len(offers)+1:02d}"/"offer.json"
    blocked = {}
    if terminal.is_file():
        offers.append(read(terminal))
        blocked = offers[-1]["blocked"]
    stats = shape_metrics(last["wall"])
    from optimization.hip_forge_envelope import delivery_floor, generalization
    ready = s["release"] and min(last["wall"].values())>=delivery_floor()
    if not pilot:
        require(s["delivery_ready"]==ready,"incorrect panel floor")
    status = outcome(s,blocked=blocked) if run["within_budget"] else "budget_stop"
    times = call_times(raw)
    comparable = not (arm=="K" and not s["rounds"] and blocked
                      and set(blocked.values())=={"no_legal_mechanism"})
    return dict(task=key,index=i,pci=ctx["pci"],arm=arm,thinking=ctx["thinking"],origin=s["origin"],
                model=ctx["model"],profile=ctx.get("model_profile"),shapes_hash=ctx["shape_set_sha256"],
                comparable=comparable,origin_thinking=mode,
                commit=ctx["commit"],anchor=s["baseline"]["candidate_id"],initial=s["baseline"]["report_sha256"],
                autonomous_c0_pass=initial["autonomous"],package_correct=True,delivery_ready=ready,
                coverage=generalization(list(last["wall"].values()),len(last["wall"])),
                eligible=comparable and status=="passed" and initial["autonomous"],status=status,source=sha(out/"result.json"),
                end_to_end=stats["geomean"],vs_p0=ratio(call_times(raw0),times),full_call_us=times,
                cost=cost,origin_cost=cost0,seconds=run["elapsed"],windows=len(seen),plan=stamp,
                promotions=sum(r["promote"] for r in s["rounds"]),stop=s["stop"],
                actions=dict(Counter(r.get("action","none") for r in s["rounds"])),
                formal_performance_eligible=run["formal_performance_eligible"],checkpoint_d=seal,
                **stats,**stall_counts(offers,s["rounds"],s["stop"]))


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("deployment", type=Path)
    cli.add_argument("task")
    cli.add_argument("--index", type=int, required=True)
    cli.add_argument("--thinking", required=True, choices=("on","off","selective"))
    cli.add_argument("--arms", nargs="+", choices=("M","K","F","S"), default=["M","K","F","S"])
    args = cli.parse_args()
    rows = joined_panel(args.deployment.resolve(),args.task,args.index,[(a,args.thinking) for a in args.arms])
    print(json.dumps(rows,sort_keys=True))
