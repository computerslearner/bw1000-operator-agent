import json

from scripts.prepare_paired_agent_holdout import prepare


def test_readiness_uses_real_contract_hashes_and_has_no_execution():
    record = prepare()
    assert record["status"] == "ready_for_server_input_materialization"
    assert record["model_dispatched"] is False
    assert record["device_runs"] == 0
    assert len(record["shape_set_sha256"]) == 64
    assert set(record["tasks"]) == {"matmul_v1", "layernorm_compat_v1", "reduce_sum_v1"}
    for task in record["tasks"].values():
        assert len(task["task_hash"]) == 64
        assert task["performance_shape_count"] == 2
        assert task["uniform_case_count"] == 4
        assert task["total_contract_rows"] >= 3
