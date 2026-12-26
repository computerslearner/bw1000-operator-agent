from optimization.v2_contract import build_rows, contract_manifest


def test_v2_contract_has_twenty_uniform_cases():
    rows = build_rows("matmul_v1")
    assert len(rows) == 20
    assert len({row["shape_id"] for row in rows}) == 10
    assert {row["bucket"] for row in rows} == {"small", "medium", "large"}


def test_v2_contract_binds_shape_digest_and_marks_draft():
    manifest = contract_manifest("reduce_sum_v1")
    assert manifest["schema_version"] == "thesis-dev-v2-contract"
    assert len(manifest["shape_set_sha256"]) == 64
    assert manifest["performance_shape_count"] == 10
    assert manifest["status"].startswith("contract_draft")
