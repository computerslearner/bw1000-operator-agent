from optimization.resource_model import (matmul_dispatch_plan, matmul_resource_candidates,
                                         matmul_shape_family, resource_summary, row_dispatch_plan,
                                         row_resource_candidates, row_shape_family)


SNAPSHOT = {
    "identity": {"arch": "gfx936", "wavefront_size": 64, "compute_units": 80},
    "limits": {"lds_bytes_per_block": 65536, "max_threads_per_block": 1024},
}


def test_matmul_candidates_are_resource_bounded():
    shape = {"shape_id": "L03", "family": "matmul", "dtype": "float16", "values": [512, 4096, 4096]}
    rows = matmul_resource_candidates(shape, SNAPSHOT)
    assert len(rows) == 4
    assert all(row["source"] == "prediction" for row in rows)
    assert all(row["lds_bytes"] <= 65536 for row in rows)
    assert rows[1]["mechanism"] == "mmac64"


def test_row_candidates_expose_wave_and_tail_prediction():
    rows = row_resource_candidates({"values": [257, 1003]}, SNAPSHOT)
    assert rows
    assert {row["waves_per_block"] for row in rows} >= {1, 2}
    assert any(row["tail"]["rows"] for row in rows)


def test_grouping_preserves_per_row_work_and_respects_device_cap():
    shape = {"values": [4096, 1024]}
    grouped = row_dispatch_plan(shape, SNAPSHOT)["preferred_candidates"][0]
    assert (grouped["grid_blocks"], grouped["threads"], grouped["lanes_per_row"]) == (2048, 256, 128)
    assert grouped["vector_width"] == 2 and grouped["max_columns_per_lane"] == 8
    capped = {"limits": {"max_threads_per_block": 128}}
    for dims in ([4096, 1024], [512, 4096], [1, 128], [257, 1003]):
        choices = row_dispatch_plan({"values": dims}, capped)["preferred_candidates"]
        assert choices and all(c["threads"] <= 128 for c in choices)


def test_summary_keeps_dynamic_fields_unknown():
    summary = resource_summary({"shape_id": "S01", "family": "matmul", "dtype": "float16", "values": [16, 16, 16]}, SNAPSHOT)
    assert summary["unknown_fields"]
    assert summary["measured_fields"] == []


def test_matmul_shape_families_cover_square_wide_tall_and_tail():
    assert matmul_shape_family({"values": [16, 16, 16]}) == "small"
    assert matmul_shape_family({"values": [512, 4096, 4096]}) == "wide"
    assert matmul_shape_family({"values": [4096, 512, 4096]}) == "tall"
    assert matmul_shape_family({"values": [512, 512, 512]}) == "square"
    assert matmul_shape_family({"values": [257, 1025, 513]}) == "irregular_tail"


def test_matmul_dispatch_plan_keeps_prediction_boundary():
    plan = matmul_dispatch_plan({"shape_id": "M04", "values": [257, 1025, 513]}, SNAPSHOT)
    assert plan["family"] == "irregular_tail"
    assert plan["fallback"] == "parent_tail_safe"
    assert plan["source"] == "prediction"
    assert "dynamic_mmac" in plan["unknown_fields"]
    assert plan["tail_strategy"] == "split_main_and_residual_tiles"
    assert plan["preferred_candidates"][0]["padded_flops_over_useful"] <= plan["preferred_candidates"][1]["padded_flops_over_useful"]
    assert all("tail_waste_class" in item for item in plan["preferred_candidates"])


def test_row_dispatch_distinguishes_decode_wide_tall_and_tail():
    assert row_shape_family({"values": [1, 128]}) == "small_decode"
    assert row_shape_family({"values": [512, 4096]}) == "wide_rows"
    assert row_shape_family({"values": [4096, 256]}) == "tall_batch"
    assert row_shape_family({"values": [257, 1003]}) == "irregular_tail"
    plan = row_dispatch_plan({"shape_id": "M04", "values": [257, 1003]}, SNAPSHOT)
    assert plan["tail_strategy"] == "split_main_and_residual_rows"
    assert plan["preferred_candidates"][0]["padded_elements_over_useful"] <= plan["preferred_candidates"][1]["padded_elements_over_useful"]
