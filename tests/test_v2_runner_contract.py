from runner.task_registry import get_task_adapter
from optimization.shape_registry import load_shape_spec


def test_v2_shape_spec_is_consumed_without_mutating_v1_cases():
    adapter = get_task_adapter("matmul_v1")
    rows, policy = adapter.load_contract("all", shape_spec="configs/thesis_dev_v2_shapes.json")
    assert len(rows) == 21
    assert len({row["shape_id"] for row in rows}) == 10
    assert policy["shape_set_version"] == "thesis-dev-v2-shapes"
    assert policy["shape_set_sha256"]
    assert rows[-1]["case_id"] == "S02-zeros"


def test_v1_contract_stays_at_original_shape_count():
    adapter = get_task_adapter("matmul_v1")
    rows, _ = adapter.load_contract("all")
    assert {row["shape_id"] for row in rows} == {"D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08"}


def test_request_binding_includes_shape_set_digest():
    adapter = get_task_adapter("matmul_v1")
    spec = "configs/thesis_dev_v2_shapes.json"
    adapter.validate_request({"task_key": adapter.key, "scope": "all",
                              "shape_spec": spec, "task_hash": adapter.contract_hash(spec)})


def test_all_registered_v2_tasks_expose_the_same_ten_shape_protocol():
    for row in load_shape_spec()["tasks"]:
        rows, policy = get_task_adapter(row["task_key"]).load_contract(
            "all", shape_spec="configs/thesis_dev_v2_shapes.json")
        assert len({item["shape_id"] for item in rows}) == 10
        assert len(rows) == 21
        assert policy["shape_set_version"] == "thesis-dev-v2-shapes"
