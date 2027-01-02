import pytest

from analysis.hip_forge_pilot import check_usage, outcome


def test_unfinished_rows_need_bound_stop_evidence(tmp_path):
    from analysis.hip_forge_pilot import unfinished
    from agent.hip_forge_generation import save
    folder=tmp_path/"observations/q07/row"
    assert unfinished(folder,4)["status"]=="missing"
    marker=tmp_path/"temp/interruption-row.json"
    save(marker,dict(path=str(folder),worker_stopped=True,status="operator_aborted",card=4,
                     formal_performance_eligible=False,reason="operator stop",settled=1,requests=3))
    assert unfinished(folder,4)["status"]=="operator_aborted"
    with pytest.raises(ValueError):
        unfinished(folder,5)
    other=folder.with_name("other")
    save(other/"budget-stop.json",dict(reason="time"))
    assert unfinished(other,4)["status"]=="budget_stop"


def test_missing_or_budget_stop_never_counts_as_rejection():
    assert outcome(None) == "missing"
    assert outcome({"stop":"budget:time","release":True}) == "budget_stop"
    assert outcome({"stop":"model_failure","release":False}) == "failed"
    assert outcome({"stop":"no_refinement_event","release":True}) == "passed"
    initial = {"stop":"no_eligible_group","release":True}
    assert outcome(initial, blocked={"x":"budget","y":"budget"}) == "budget_stop"
    assert outcome(initial, blocked={"x":"stall_cooldown"}) == "passed"


def test_independent_usage_accounting():
    row = {"prompt_tokens":10,"completion_tokens":35,"reasoning_tokens":30,"content_tokens":5}
    used = dict(tokens=90,requests=2,charged_tokens=10,reasoning_tokens=60,content_tokens=10,
                prompt_tokens=20,unknown_usage=False)
    check_usage([row,row],used)
    for key in ["tokens","requests","prompt_tokens","reasoning_tokens","content_tokens","charged_tokens"]:
        with pytest.raises(ValueError):
            check_usage([row,row],dict(used,**{key:1}))
    with pytest.raises(ValueError):
        check_usage([dict(row,content_tokens=35),row],used)
