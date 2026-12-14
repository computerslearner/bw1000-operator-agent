import pytest

from optimization.dispatch_policy import (audit_matmul_source_dispatch, build_dispatch_table,
                                          build_matmul_dispatch_table, build_row_dispatch_table,
                                          select_variant, validate_dispatch_table)
from optimization.stage_protocol import build_stage_card, validate_stage_decision


def test_dispatch_table_covers_registered_shapes():
    shapes = [{"shape_id": "S01", "bucket": "small"}, {"shape_id": "L01", "bucket": "large"}]
    table = build_dispatch_table(shapes, {"S01": "small_scalar", "L01": "large_mmac"}, fallback="parent")
    validate_dispatch_table(table, ["S01", "L01"])
    assert select_variant(table, "L01") == "large_mmac"


def test_dispatch_table_rejects_duplicate_rows():
    table = {"version": "shape-dispatch-v2", "fallback": "parent", "rows": [
        {"shape_id": "S01", "variant": "a", "fallback": "parent"},
        {"shape_id": "S01", "variant": "b", "fallback": "parent"},
    ]}
    with pytest.raises(ValueError):
        validate_dispatch_table(table, ["S01"])


def test_stage_card_requires_shape_scope_and_locked_axis():
    card = build_stage_card("tiling_resource", "matmul_v1", ["S01", "L01"], hardware_evidence_ids=["hw:1"])
    decision = {
        "stage": "tiling_resource", "role": "plan", "hypothesis": "L01 needs larger tile",
        "affected_shapes": ["L01"], "unchanged_shapes": ["S01"], "risk_shapes": [],
        "candidate_scope": "shape_family",
        "stop_if": ["L01 regresses"],
    }
    validate_stage_decision(decision, card)
    with pytest.raises(ValueError, match="partition"):
        validate_stage_decision({**decision, "unchanged_shapes": []}, card)
    assert "BM" in card["allowed_changes"]


def test_matmul_dispatch_table_separates_wide_tall_square_and_tail():
    shapes = [
        {"shape_id": "S01", "values": [16, 16, 16]},
        {"shape_id": "L01", "values": [512, 512, 512]},
        {"shape_id": "L03", "values": [512, 4096, 4096]},
        {"shape_id": "L04", "values": [4096, 512, 4096]},
        {"shape_id": "M04", "values": [257, 1025, 513]},
    ]
    table = build_matmul_dispatch_table(shapes)
    validate_dispatch_table(table, [shape["shape_id"] for shape in shapes])
    families = {row["shape_id"]: row["family"] for row in table["rows"]}
    assert families == {"S01": "small", "L01": "square", "L03": "wide",
                        "L04": "tall", "M04": "irregular_tail"}
    assert all(row["resource_plan"]["source"] == "prediction" for row in table["rows"])


def test_row_dispatch_table_separates_shape_families():
    shapes = [
        {"shape_id": "S01", "values": [1, 128]},
        {"shape_id": "M01", "values": [128, 1024]},
        {"shape_id": "L03", "values": [512, 4096]},
        {"shape_id": "L04", "values": [4096, 256]},
        {"shape_id": "M04", "values": [257, 1003]},
    ]
    table = build_row_dispatch_table(shapes, operator="rmsnorm")
    validate_dispatch_table(table, [shape["shape_id"] for shape in shapes])
    families = {row["shape_id"]: row["family"] for row in table["rows"]}
    assert families == {"S01": "small_decode", "M01": "wide_rows",
                        "L03": "wide_rows", "L04": "tall_batch",
                        "M04": "irregular_tail"}


def test_matmul_source_audit_detects_final_shape_override():
    source = """
def _pick_tile(block, threads, M=None, N=None, K=None):
    block_m = block_n = block_k = 64
    if M == 512 and N == 512 and K == 512:
        block_m, block_n = 64, 128
    if threads <= 128:
        block_m, block_n = 64, 64
    if M == 512 and N == 512 and K == 512 and block >= 256:
        block_m, block_n = 64, 128
    return block_m, block_n, block_k
"""
    result = audit_matmul_source_dispatch(source)
    assert result["status"] == "ok"
    assert result["shape_override_after_generic"] is True


def test_matmul_source_audit_flags_overwritten_shape_override():
    source = """
def _pick_tile(block, threads, M=None, N=None, K=None):
    block_m = block_n = block_k = 64
    if M == 512 and N == 512 and K == 512:
        block_m, block_n = 64, 128
    if threads <= 128:
        block_m, block_n = 64, 64
    return block_m, block_n, block_k
"""
    result = audit_matmul_source_dispatch(source)
    assert result["status"] == "ok"
    assert result["shape_override_after_generic"] is False


def test_source_preflight_rejects_overwritten_matmul_dispatch():
    from agent.source_preflight import validate_sources
    source = """
def _pick_tile(block, threads, M=None, N=None, K=None):
    block_m = block_n = block_k = 64
    if M == 512 and N == 512 and K == 512:
        block_m, block_n = 64, 128
    if threads <= 128:
        block_m, block_n = 64, 64
    return block_m, block_n, block_k

def build(M, N, K, block=256, threads=128):
    return _pick_tile(block, threads, M, N, K)
"""
    with pytest.raises(ValueError, match="overwritten"):
        validate_sources({"kernel.py": source.encode()}, "kernel.py", 3)
