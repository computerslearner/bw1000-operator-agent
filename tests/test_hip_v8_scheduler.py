from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class _FakeTensor:
    shape = ()
    dtype = "torch.float16"

    def __sub__(self, other):
        return self

    def __rmul__(self, other):
        return self

    def __radd__(self, other):
        return self

    def abs(self):
        return self

    def __gt__(self, other):
        return _FakeMask()

    def sum(self):
        return self

    def max(self):
        return self

    def item(self):
        return 0.0


class _FakeMask:
    def sum(self):
        return self

    def item(self):
        return 0


class _FakeFinite:
    def all(self):
        return True


def _fake_torch_module() -> types.ModuleType:
    torch = types.ModuleType("torch")
    torch.float16 = object()
    torch.full = lambda *args, **kwargs: _FakeTensor()
    torch.isfinite = lambda value: _FakeFinite()
    torch.cuda = SimpleNamespace(synchronize=lambda: None)
    return torch


class TestHipV8Scheduler(unittest.TestCase):
    def _make_engine(self, assessments):
        from agent import hip_skeleton_agent as mod

        engine = mod.LiveBW1000EvaluationEngine.__new__(mod.LiveBW1000EvaluationEngine)
        engine.task_key = "add_relu_fp16_v1"
        engine.shape_spec = "configs/thesis_dev_v2_shapes.json"
        engine.atol = 1e-3
        engine.rtol = 1e-3
        engine.is_matmul = False
        engine.store = object()
        engine.abi = SimpleNamespace(
            axes=("M", "N"),
            args=("x",),
            render_abi_preamble=lambda dims, symbol: "",
        )
        engine.task = SimpleNamespace(
            output_dtype="float16",
            output_shape=lambda inp: (),
            reference=SimpleNamespace(reference=lambda inp: _FakeTensor()),
        )
        engine.compiler = SimpleNamespace(
            compile_code_object=lambda *args, **kwargs: SimpleNamespace(elf_bytes=b"elf", asm_text="")
        )
        calls = []

        class _Evaluator:
            def compare_five_windows(self, *args, **kwargs):
                calls.append((args, kwargs))
                return [{"label": "synthetic"}]

            def collect_triple_pmc(self, *args, **kwargs):
                return None

        engine.evaluator = _Evaluator()
        engine._make_cases = lambda dims: [("uniform", (_FakeTensor(),))]
        engine._compare_calls = calls
        engine._assessments = iter(assessments)
        return engine

    @staticmethod
    def _assessment(statuses, speedups=None, iqrs=None):
        speedups = speedups or {sid: 1.30 for sid in statuses}
        iqrs = iqrs or {sid: [0.01, 0.01, 0.01] for sid in statuses}
        return {
            "gates": [{"stable": True, "noise": 0.01}, {"stable": True, "noise": 0.01}],
            "shapes": {
                sid: {"status": statuses[sid], "speedups": [speedups[sid]] * 3, "relative_iqrs": iqrs[sid]}
                for sid in statuses
            },
        }

    def _run_candidate(self, engine, statuses_first, statuses_second):
        from agent import hip_skeleton_agent as mod

        engine._assessments = iter([statuses_first, statuses_second])
        fake_torch = _fake_torch_module()
        portfolio = SimpleNamespace(
            variants={},
            with_variant=lambda variant: portfolio,
        )
        variant = SimpleNamespace(
            hip_source="extern \"C\" __global__ void sk() {}",
            launch_spec=SimpleNamespace(
                symbol="sk",
                resolve_for_dims=lambda axes, dims, argc: {
                    "symbol": "sk",
                    "args": [],
                    "grid": (1, 1, 1),
                    "block": (64, 1, 1),
                    "shared": 0,
                    "workspace": [],
                },
            ),
        )
        rows = [
            {"shape_id": "S01", "values": [1, 1]},
            {"shape_id": "S02", "values": [1, 2]},
        ]

        def next_assessment(*args, **kwargs):
            return next(engine._assessments)

        with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
             mock.patch.object(mod, "preflight_hip_variant_v7", return_value=SimpleNamespace(passed=True, errors=[])), \
             mock.patch.object(mod, "register_portfolio_bundle", return_value=SimpleNamespace(id="cand")), \
             mock.patch.object(mod, "checked_graph"), \
             mock.patch.object(mod, "LaunchGraph", return_value=object()), \
             mock.patch.object(mod, "prepare_launch_or_fallback", return_value=(lambda *args: None, "prepared")), \
             mock.patch.object(mod, "assess_windows", side_effect=next_assessment):
            return engine.evaluate_candidate(
                task_key="add_relu_fp16_v1",
                regime_id="r0",
                rows=rows,
                portfolio=portfolio,
                g0_bundle_id="g0",
                parent_bundle_id="g0",
                variant=variant,
                work_dir=Path("tests") / "_scheduler_tmp",
                collect_pmc=False,
            )

    def test_gain_and_unstable_reconfirms_with_cache_invalidation(self):
        first = self._assessment(
            {"S01": "gain", "S02": "unstable"},
            speedups={"S01": 1.30, "S02": 1.26},
        )
        second = self._assessment({"S01": "gain", "S02": "gain"})
        engine = self._make_engine([first, second])
        outcome = self._run_candidate(engine, first, second)
        self.assertTrue(outcome.reconfirmed)
        self.assertEqual(len(engine._compare_calls), 2)
        self.assertTrue(engine._compare_calls[1][1]["invalidate_aa_cache"])

    def test_outlier_unstable_conflict_signal_contains_shape_partition(self):
        first = self._assessment(
            {"S01": "gain", "S02": "unstable"},
            speedups={"S01": 1.30, "S02": 1.26},
        )
        second = self._assessment(
            {"S01": "gain", "S02": "unstable"},
            speedups={"S01": 1.30, "S02": 1.26},
        )
        engine = self._make_engine([first, second])
        outcome = self._run_candidate(engine, first, second)
        self.assertEqual(outcome.conflict_signal["conflict_kind"], "outlier_unstable")
        self.assertEqual(outcome.conflict_signal["gain_shapes"], ["S01"])
        self.assertEqual(outcome.conflict_signal["outlier_shapes"], ["S02"])
        self.assertEqual(outcome.conflict_signal["recommendation"], "split_regime_isolate_outliers")

    def test_two_all_flat_passes_emit_stagnation_signal(self):
        from agent.hip_skeleton_agent import build_judge_payload

        state = {
            "r0": {
                "shape_timings": {},
                "consecutive_failures": 0,
                "promoted_count": 0,
                "tried_knobs": [],
                "consecutive_all_flat": 2,
                "flat_stagnation_signal": {
                    "consecutive_all_flat": 2,
                    "recommendation": "switch_algorithm_axis_or_core_slot",
                },
            }
        }
        payload = build_judge_payload(
            arm="full_isa_pmc",
            task_key="add_relu_fp16_v1",
            round_idx=2,
            max_rounds=6,
            grouped_shapes={"r0": [{"shape_id": "S01", "values": [1, 1]}]},
            regime_state=state,
            history=[],
        )
        self.assertEqual(payload["regimes"][0]["flat_stagnation_signal"]["consecutive_all_flat"], 2)

    def test_blind_hip_excludes_flat_stagnation_signal(self):
        from agent.hip_skeleton_agent import build_judge_payload

        state = {
            "r0": {
                "shape_timings": {},
                "consecutive_failures": 0,
                "promoted_count": 0,
                "tried_knobs": [],
                "flat_stagnation_signal": {
                    "consecutive_all_flat": 2,
                    "recommendation": "switch_algorithm_axis_or_core_slot",
                },
            }
        }
        payload = build_judge_payload(
            arm="blind_hip",
            task_key="add_relu_fp16_v1",
            round_idx=2,
            max_rounds=6,
            grouped_shapes={"r0": [{"shape_id": "S01", "values": [1, 1]}]},
            regime_state=state,
            history=[],
        )
        self.assertNotIn("flat_stagnation_signal", payload["regimes"][0])


if __name__ == "__main__":
    unittest.main()
