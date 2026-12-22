import pytest

from scripts.paired_agent_holdout_controller import aa_drift, build_plan


def test_plan_expands_all_frozen_sequences_without_dispatch():
    plan = build_plan()
    assert plan["status"] == "baseline_and_aa_ready_pending_model_dispatch"
    assert plan["model_dispatched"] is False
    assert plan["device_runs"] == 0
    assert plan["sequence_count"] == 36
    assert len(plan["sequences"]) == 36
    assert {row["arm"] for row in plan["sequences"]} == {"fixed", "blind_single_g0", "feedback_single_g0", "diverse_recovery"}


def test_aa_drift_calculates_task_specific_margin():
    result = aa_drift([
        {"timing": {"shapes": [{"shape_id": "H01", "wall_speedup": 1.02}, {"shape_id": "H02", "wall_speedup": 0.99}]}},
        {"timing": {"shapes": [{"shape_id": "H01", "wall_speedup": 0.98}, {"shape_id": "H02", "wall_speedup": 1.01}]}}
    ])
    assert result["stable"] is True
    assert result["max_relative_drift"] > 0
    assert result["promotion_margin"] >= 0.03


def test_aa_drift_rejects_missing_shape():
    with pytest.raises(ValueError, match="cover H01 and H02"):
        aa_drift([{"timing": {"shapes": [{"shape_id": "H01", "wall_speedup": 1.0}]}},
                  {"timing": {"shapes": [{"shape_id": "H01", "wall_speedup": 1.0}]}}])
