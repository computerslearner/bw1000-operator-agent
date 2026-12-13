import json

import pytest

from optimization.shape_registry import (
    SHAPE_SPEC_VERSION,
    load_shape_spec,
    shape_matrix,
    shape_set_digest,
    task_shapes,
    validate_shape_set,
)


def test_v2_registry_has_ten_shapes_and_fixed_buckets():
    spec = load_shape_spec()
    summary = validate_shape_set(spec)
    assert spec["spec_version"] == SHAPE_SPEC_VERSION
    assert len(spec["tasks"]) == 10
    assert all(counts == {"small": 2, "medium": 4, "large": 4}
               for counts in summary["shape_counts"].values())
    assert spec["shape_set_sha256"] == shape_set_digest(spec)


def test_matmul_shape_matrix_keeps_tail_and_source_metadata():
    rows = shape_matrix("matmul_v1")
    assert len(rows) == 10
    assert rows[0]["bucket"] == "small"
    assert any(row["has_tail"] for row in rows)
    assert all(row["source"] for row in rows)


def test_registry_rejects_wrong_bucket_count():
    spec = load_shape_spec()
    spec["tasks"][0]["shapes"] = spec["tasks"][0]["shapes"][:-1]
    with pytest.raises(ValueError, match="exactly ten"):
        validate_shape_set(spec, task_key="add_relu_fp16_v1")
