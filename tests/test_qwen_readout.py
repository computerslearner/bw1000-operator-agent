import unittest

from scripts.summarize_qwen_stability import describe, leaf_ids


class ReadoutTests(unittest.TestCase):
    def test_no_subset_geomean(self):
        case = {"pytorch_us": 12, "candidate_us": 4, "vs_pytorch": 3}
        sample = {"parent": {"shapes": {"M01": case}}, "mixed": {"shapes": {"M01": case}}}
        self.assertAlmostEqual(describe(sample, {"M01"})["mixed"]["geomean_vs_pytorch"], 3)
        with self.assertRaises(ValueError):
            describe(sample, {"M01", "M02"})
        case["vs_pytorch"] = 4
        with self.assertRaises(ValueError):
            describe(sample, {"M01"})

    def test_duplicate_raw_measurement_fails(self):
        w = {"report": {"per_shape_sha256": {"A": "reused"}}}
        with self.assertRaises(ValueError):
            leaf_ids([w, w])

    def test_engineering_control_rejects_different_block(self):
        from scripts.check_qwen_reduce_control import patch
        src = {"block_x": 256, "hip_source": "hlk_kahan_add_f32(local_sum, local_comp, val);"
               "// Shared memory for block reduction\nhlk_block_sum_f32(local_sum, smem)"}
        result = patch(src)
        self.assertEqual(result["shared_bytes_expr"], "256 * 8")
        self.assertIn("residual", result["hip_source"])
        with self.assertRaises(ValueError):
            patch({**src, "block_x": 512})

    def test_timeout_is_not_a_failed_validation(self):
        from unittest.mock import patch
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts.summarize_qwen_stability import MODEL, repair_readout, save
        with TemporaryDirectory() as tmp, patch("scripts.summarize_qwen_stability.binding"):
            folder = Path(tmp) / "repair/reduce_sum_v1"
            folder.mkdir(parents=True)
            save(folder / "baseline.json", {"expected": "d", "replay": {
                "diagnostic": "d", "stage": "gate2_correctness"}})
            save(folder.parent / "interruption.json", {"stage": "timeout", "model": MODEL,
                                                      "seed": 3101, "arm": "standard"})
            self.assertEqual(repair_readout(Path(tmp))["completed"], 0)
            save(folder / "outcome.json", {})
            with self.assertRaises(ValueError):
                repair_readout(Path(tmp))
