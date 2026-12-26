from agent.role_prompts import build_role_prompts, role_contract
from optimization.stage_protocol import build_stage_card


def test_role_contracts_are_compact_and_distinct():
    prompts = build_role_prompts(build_stage_card("parallel_mapping", "matmul_v1", ["S01", "M01"]))
    assert set(prompts) == {"profile", "plan", "code", "debug"}
    assert "bottleneck" in prompts["profile"]["required_fields"]
    assert "edits" in prompts["code"]["required_fields"]
    assert "failure_kind" in prompts["debug"]["required_fields"]
