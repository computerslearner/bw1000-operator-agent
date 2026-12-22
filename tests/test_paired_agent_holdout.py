import hashlib
import json

import pytest

from optimization.shape_registry import (
    PAIRED_AGENT_SHAPE_SPEC_VERSION,
    load_shape_spec,
    shape_set_digest,
    validate_shape_set,
)
from runner.task_registry import get_task_adapter


def test_paired_holdout_registry_is_distinct_and_complete():
    spec = load_shape_spec("configs/paired_agent_holdout_v1.json")
    summary = validate_shape_set(spec)
    assert spec["spec_version"] == PAIRED_AGENT_SHAPE_SPEC_VERSION
    assert summary["task_keys"] == ["matmul_v1", "layernorm_compat_v1", "reduce_sum_v1"]
    assert all(counts == {"small": 0, "medium": 1, "large": 1}
               for counts in summary["shape_counts"].values())
    assert spec["shape_set_sha256"] == shape_set_digest(spec)


def test_paired_holdout_task_contracts_bind_to_real_runner_hashes():
    spec = load_shape_spec("configs/paired_agent_holdout_v1.json")
    for task in spec["tasks"]:
        adapter = get_task_adapter(task["task_key"])
        rows, policy = adapter.load_contract("all", shape_spec="configs/paired_agent_holdout_v1.json")
        assert policy["shape_set_version"] == PAIRED_AGENT_SHAPE_SPEC_VERSION
        assert policy["shape_set_sha256"] == spec["shape_set_sha256"]
        assert {row["shape_id"] for row in rows} == {"H01", "H02"}
        task_hash = adapter.contract_hash("configs/paired_agent_holdout_v1.json")
        assert len(task_hash) == 64


def test_unregistered_shape_path_is_rejected():
    adapter = get_task_adapter("matmul_v1")
    with pytest.raises(ValueError, match="registered project config"):
        adapter.contract_hash("configs/thesis_dev_v2_shapes_copy.json")


def test_task_hash_ignores_python_bytecode_cache(tmp_path):
    adapter = get_task_adapter("matmul_v1")
    before = adapter.contract_hash("configs/paired_agent_holdout_v1.json")
    cache = adapter.directory / "__pycache__" / "reference.cpython-test.pyc"
    cache.parent.mkdir(exist_ok=True)
    cache.write_bytes(b"runtime-only-bytecode")
    try:
        assert adapter.contract_hash("configs/paired_agent_holdout_v1.json") == before
    finally:
        cache.unlink(missing_ok=True)


def test_task_hash_uses_posix_relative_paths():
    adapter = get_task_adapter("matmul_v1")
    value = adapter.contract_hash("configs/paired_agent_holdout_v1.json")
    assert value == "e61db42d06db888f95b1c0f70b1aaa56b180845baba87ed0b9c6aefef2f424cc"
