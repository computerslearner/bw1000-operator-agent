from unittest.mock import patch
import pytest
from agent.hip_forge_generation import save,digest
from agent.hip_forge_protocol import plan,cohort
from agent.hip_forge_search import hw_menu


@pytest.mark.parametrize("arm", ["M","K","F","S"])
@pytest.mark.parametrize("thinking",["on","off","selective"])
@pytest.mark.parametrize("origin",["C0","B"])
def test_mainline_accepts_exact_start_and_mode(tmp_path, arm, thinking, origin):
    cfg=cohort()
    key=cfg["core"][0]
    placement=cfg["tasks"][key]
    root=tmp_path/"batch/repo"
    prefix=root.parent/"observations/q07"/(key+"-d0-")
    start=prefix.with_name(prefix.name+("origin-"+thinking if thinking!="off" else "origin"))
    context=dict(commit="new",task_key=key,seed=1,pci=placement["pci"],cohort=digest(cfg),index=0,thinking=thinking)
    save(start/"result.json",dict(context=context,within_budget=True,initial=dict(
        autonomous=origin=="C0",origin=origin)))
    args=dict(mode="body",commit="new",task=key,index=0,card=placement["card"],arm=arm,thinking=thinking,
              experiment="search",max_tokens=16384,planner="hw_bottleneck",start=str(start),profile_initial=False,
              safety=str(tmp_path/placement["safety"]),out=str(prefix)+arm+"-"+thinking)
    with patch("agent.hip_forge_protocol.private_draws",return_value=[1,2,3]):
        r=plan(args,root)
        assert r["p0"]==origin and r["allowances"]["search"]["requests"]>0
        for changes in [dict(planner=None),dict(planner="m2"),dict(out=str(prefix)+"HW"),dict(start=str(prefix))]:
            with pytest.raises((ValueError,FileNotFoundError)):
                plan({**args,**changes},root)


def test_d_registration_only_releases_verified_members(tmp_path):
    from agent.hip_forge_checkpoint import checkpoint, eligible
    from agent.hip_forge_runtime import sha
    root=tmp_path/"formal"
    out=root/"observations/q07/task-d0-M-selective"
    ctx=dict(commit="frozen",task_key="task",pci="pci",index=0,arm="M",
             model_profile="qwen-local",thinking="selective",origin_thinking="selective")
    save(root/"deployment.json",{"commit":"frozen"})
    seal=tmp_path/"checkpoint-d/manifest.json"
    row=dict(ctx,experiment="search")
    manifest=dict(commit="frozen",q08_passed=True,
                  deployments={"formal":dict(sha256=sha(root/"deployment.json"),members={
                      "observations/q07/task-d0-M-selective":row})})
    save(seal,manifest)
    pin=sha(seal)
    with pytest.raises(ValueError):
        checkpoint(root,out,ctx,"search",pin)
    seal.chmod(0o444)
    assert checkpoint(root,out,ctx,"search",pin)==pin
    assert eligible("search",{"release":True},True,pin)
    assert not eligible("search",{"release":False},True,pin)
    assert not eligible("search",{"release":True},False,pin)
    assert not eligible("generation",{"release":True},True,pin)
    assert not eligible("search",{"release":True},True,None)
    for change in (dict(pci="wrong"),dict(commit="changed"),dict(arm="K"),
                   dict(index=2),dict(model_profile="remote"),dict(origin_thinking="on")):
        with pytest.raises(ValueError):
            checkpoint(root,out,dict(ctx,**change),"search",pin)
    for digest_ in [None,"tampered"]:
        with pytest.raises(ValueError):
            checkpoint(root,out,ctx,"search",digest_)
    with pytest.raises(ValueError):
        checkpoint(root,out.with_name("other"),ctx,"search",pin)
    seal.chmod(0o600)


def test_restricted_menu_never_discovers_loop_edit():
    perms={"family":["catalog/vec_width=4","slot_patch/test","custom_hip_patch"]}
    assert hw_menu(None,perms,[],stage=2,arm="K")=={"family":["catalog/vec_width=4"]}


def test_q08_rejects_synthetic_holdout_before_opening_or_admitting(tmp_path,capsys):
    from scripts.hip_forge import main
    fake=tmp_path/"synthetic-blind.json"
    args=["--task",cohort()["core"][0],"--card","4","--index","0","--safety",str(tmp_path),
          "--out",str(tmp_path/"run"),"--holdout-spec",str(fake)]
    with patch("scripts.hip_forge.admit_bw1000_compute_card") as admit, \
         patch("scripts.hip_forge.deployment") as lookup, pytest.raises(SystemExit) as err:
        main(args)
    assert err.value.code==2 and "--holdout-spec" in capsys.readouterr().err
    admit.assert_not_called()
    lookup.assert_not_called()
    assert not (tmp_path/"run").exists()


@pytest.mark.parametrize("mechanism",["custom_hip_patch","custom_hip_patch/launch_body","slot_patch/LOOP_BODY_0"])
@pytest.mark.parametrize("attempt",[0,1])
def test_q08_no_code_in_directory_arm_even_during_repair(mechanism,attempt):
    from agent.hip_forge_actions import materialize_action
    from optimization.hip_safe_baseline import build_safe_portfolio
    from optimization.hip_geometry_routing import group_shapes
    portfolio=build_safe_portfolio(cohort()["core"][0])
    locked=dict(regime=next(iter(group_shapes(portfolio))),mechanism=mechanism,
                context=dict(planner="hw_bottleneck",arm="K"))
    with pytest.raises(ValueError,match="arm or slot denied"):
        materialize_action(portfolio,locked,{},tag="tampered",arm="K",attempt=attempt)


def test_rollback_confirmation_needs_pinned_generation_and_exact_device(tmp_path):
    from agent.hip_forge_runtime import sha
    cfg = cohort()
    key = cfg["core"][0]
    place = cfg["tasks"][key]
    repo = tmp_path/"new/repo"
    prefix = key+"-d0-"
    origin = tmp_path/"pilot/observations/q07"/(prefix+"origin")
    ctx = dict(commit="old",task_key=key,seed=1,pci=place["pci"],cohort=digest(cfg),index=0,thinking="off")
    save(origin/"result.json",dict(context=ctx,within_budget=True,formal_performance_eligible=False,
                                  initial=dict(autonomous=True,origin="C0")))
    args = dict(mode="body",commit="new",task=key,index=0,card=place["card"],arm="M2",thinking="off",
                experiment="search",max_tokens=12288,planner="hw_bottleneck",start=str(origin),profile_initial=False,
                safety=str(tmp_path/place["safety"]),out=str(repo.parent/"observations/q07"/(prefix+"HW")),
                paired_origin_sha256=sha(origin/"result.json"))
    with patch("agent.hip_forge_protocol.private_draws",return_value=[1,2,3]):
        assert plan(args,repo)["pci"]==place["pci"]
        for changes in [dict(paired_origin_sha256=None),dict(paired_origin_sha256="wrong"),dict(arm="M"),
                        dict(thinking="on"),dict(card=3),dict(start=str(origin.parent/(prefix+"HW")))]:
            with pytest.raises((ValueError,FileNotFoundError)):
                plan(dict(args,**changes),repo)


@pytest.mark.parametrize("task", ["matmul_v1", "reduce_sum_v1", "swiglu_fp16_v1", "residual_rmsnorm_v1"])
def test_frozen_hardware_choices_and_separate_roles(task, tmp_path):
    from types import SimpleNamespace
    from agent import hip_forge_arms as fixed, hip_forge_search as search
    from agent.hip_forge_bottleneck import attach_profiles
    from agent.hip_forge_roles import choices
    from optimization.hip_geometry_routing import group_shapes
    from optimization.hip_safe_baseline import build_safe_portfolio
    portfolio = build_safe_portfolio(task)
    groups, work = {}, {}
    menus = {}
    for arm in ("M", "K", "F", "S"):
        menus[arm] = hw_menu(portfolio, search.actions(portfolio, arm, hardware=True), [], stage=1, arm=arm)
    assert all(menu == menus["M"] for menu in menus.values())
    for rid, rows in group_shapes(portfolio).items():
        details = []
        for row in rows:
            dims = row["values"]
            details.append(dict(shape=row["shape_id"], dims=dims, grid=[80,1,1], threads=64,
                                us=13., vs_torch=.8, wall_iqr=.02, graph="g"))
            work[row["shape_id"]] = dict(output_shape=dims[:2], terms_per_result=dims[-1],
                                         cancellation_possible=True, aligned_vec_eligible=False)
        groups[rid] = dict(weakest=.8, details=details, visits=0, mechanisms=menus["M"][rid])
    offer = dict(groups=groups, planner="hw_bottleneck", remaining=10, parent_bundle="start", stall_cooldowns={})
    attach_profiles(offer,work,{})
    def respond(*args, **kw):
        assert len(str(kw["payload"]).encode()) < 53000
        return {k:v["enum"][0] if "enum" in v else "test" for k,v in kw["spec"]["properties"].items()}
    ctx = dict(planner="hw_bottleneck", arm="F", model="test")
    budget = SimpleNamespace(limits=SimpleNamespace(rounds=10), snapshot=lambda: {})
    with patch.object(fixed, "invoke", side_effect=respond) as llm:
        stamp = fixed.freeze_plan(None,budget,ctx,portfolio,{"candidate_id":"start"},offer,tmp_path)
        assert llm.call_count == 1 and llm.call_args.kwargs["role"] == "fixed_judge"
    path = tmp_path/"fixed-plan.json"
    step = fixed.read_step(path,stamp,ctx,1,choices(groups))
    assert step["batch"] == stamp and step["stage"] == 1 and step["strategy"]
    assert fixed.read_step(path,stamp,ctx,1,[]) is None
    with pytest.raises(ValueError):
        fixed.read_step(path,"forged",ctx,1,choices(groups))
    for arm in ("M", "K", "S"):
        state = dict(stage=1,pending=[],plans=0)
        with patch.object(search,"invoke",side_effect=respond) as llm, patch.object(search,"save"):
            decision = search.m2_decision(None,None,dict(ctx,arm=arm),portfolio,offer,[],tmp_path,state)
            assert llm.call_args.kwargs["role"] == ("single_agent" if arm == "S" else "judge")
            assert decision["choice"] in choices(groups)
            if arm == "K":
                assert "::catalog/" in decision["choice"]
