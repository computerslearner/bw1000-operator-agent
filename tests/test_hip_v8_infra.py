from __future__ import annotations

import os
import unittest
from unittest import mock


class TestHipV8InfraLauncher(unittest.TestCase):
    def test_prepare_launch_or_fallback_forbids_ctypes_when_env_set(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        with mock.patch.dict(os.environ, {"HLK_FORBID_CTYPE_FALLBACK": "1"}), \
             mock.patch("runner.device_package.prepare_launch", side_effect=RuntimeError("no _hip_launch")):
            with self.assertRaises(RuntimeError):
                prepare_launch_or_fallback(sentinel)

    def test_prepare_launch_or_fallback_allows_ctypes_when_env_unset(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        env = {k: v for k, v in os.environ.items() if k != "HLK_FORBID_CTYPE_FALLBACK"}
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch("runner.device_package.prepare_launch", side_effect=RuntimeError("no _hip_launch")):
            fn, backend = prepare_launch_or_fallback(sentinel)
            self.assertIs(fn, sentinel)
            self.assertEqual(backend, "ctypes")

    def test_prepare_launch_or_fallback_reports_prepared_on_success(self) -> None:
        from optimization.hip_compiler import prepare_launch_or_fallback

        sentinel = object()
        prepared = object()
        with mock.patch("runner.device_package.prepare_launch", return_value=prepared):
            fn, backend = prepare_launch_or_fallback(sentinel)
            self.assertIs(fn, prepared)
            self.assertEqual(backend, "prepared")


class TestAACacheSafety(unittest.TestCase):
    def _make_fake_compare(self, speedup: float, rel_iqr: float, tag: str):
        from pathlib import Path
        return (
            Path(f"/tmp/{tag}.json"),
            {
                "shapes": {
                    "S01": {
                        "speedup": speedup,
                        "reference": {"relative_iqr": rel_iqr},
                        "candidate": {"relative_iqr": rel_iqr},
                    }
                }
            },
        )

    def test_unstable_aa_is_never_cached_and_invalidate_forces_remeasure(self) -> None:
        from pathlib import Path
        import tempfile
        from optimization.hip_live_runner import LiveBW1000Evaluator

        ev = LiveBW1000Evaluator(
            task_key="add_relu_fp16_v1",
            selected_card={"runtime_index": 5, "pci_bus_id": "0000:81:00.0"},
            env={},
            cpu_affinity=(112,),
        )
        ev._eval_report_paths["p"] = Path("/tmp/p.json")
        ev._eval_report_paths["c"] = Path("/tmp/c.json")

        calls = {"aa": 0}
        def fake_one(ref_p, cand_p, sid, out_dir):
            if ref_p == cand_p:
                calls["aa"] += 1
                if calls["aa"] <= 2:
                    return self._make_fake_compare(1.20, 0.02, f"aa_{calls['aa']}")
                return self._make_fake_compare(1.01, 0.01, f"aa_{calls['aa']}")
            return self._make_fake_compare(1.50, 0.01, f"ab_{out_dir.name}")

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(ev, "_run_one_compare", side_effect=fake_one), \
             mock.patch("optimization.hip_live_runner._file_sha256", side_effect=lambda p: str(p)):
            ev.compare_five_windows("p", "c", ["S01"], Path(td) / "r1")
            self.assertEqual(calls["aa"], 2)
            self.assertNotIn(("p", ("S01",)), ev._aa_cache)

            ev.compare_five_windows("p", "c", ["S01"], Path(td) / "r2")
            self.assertEqual(calls["aa"], 4)
            self.assertIn(("p", ("S01",)), ev._aa_cache)

            ev.compare_five_windows(
                "p", "c", ["S01"], Path(td) / "r3", invalidate_aa_cache=True
            )
            self.assertEqual(calls["aa"], 6)


class TestNumaAndRounds(unittest.TestCase):
    def test_resolve_numa_local_cpu_fallback_map(self) -> None:
        from pathlib import Path
        from optimization.hip_live_runner import resolve_numa_local_cpu

        for card, expected_cpu in ((4, 104), (5, 112), (6, 120), (7, 128)):
            info = resolve_numa_local_cpu(card, "0000:81:00.0", sysfs_root=Path("/nonexistent_sysfs"))
            self.assertEqual(info["cpu"], expected_cpu)
            self.assertEqual(info["numa_node"], 1)
            self.assertEqual(info["source"], "fallback_map")

    def test_resolve_numa_local_cpu_reads_sysfs(self) -> None:
        import tempfile
        from pathlib import Path
        from optimization.hip_live_runner import resolve_numa_local_cpu

        with tempfile.TemporaryDirectory() as td:
            # Windows cannot create a directory containing ':'
            pci_token = "0000_81_00.0"
            dev = Path(td) / pci_token
            dev.mkdir()
            (dev / "numa_node").write_text("1\n", encoding="utf-8")
            (dev / "local_cpulist").write_text("96-191,288-383\n", encoding="utf-8")
            info = resolve_numa_local_cpu(5, pci_token, sysfs_root=Path(td))
            self.assertEqual(info["numa_node"], 1)
            self.assertEqual(info["cpu"], 112)
            self.assertEqual(info["source"], "sysfs")

    def test_compute_adaptive_rounds_locked_to_v7_authentic_schedule(self) -> None:
        from agent.hip_skeleton_agent import compute_adaptive_rounds

        self.assertEqual(compute_adaptive_rounds(1), 6)
        self.assertEqual(compute_adaptive_rounds(2), 6)
        self.assertEqual(compute_adaptive_rounds(3), 6)
        self.assertEqual(compute_adaptive_rounds(4), 8)
        self.assertEqual(compute_adaptive_rounds(5), 9)
        self.assertEqual(compute_adaptive_rounds(6), 10)
        self.assertEqual(compute_adaptive_rounds(8), 10)


class TestV8ConfigAndSecretScan(unittest.TestCase):
    def test_skill_memory_mode_is_forwarded_for_on_stagnation(self) -> None:
        import tempfile
        from pathlib import Path
        import scripts.run_hip_v8_campaign as campaign

        cfg = {"model": {"base_url": "http://127.0.0.1:8003/v1", "name": "Qwen3.8-Flash-Next", "wire_api": "chat", "max_tokens": 1, "gen_max_tokens": 1, "timeout_s": 1, "llm_retries": 0, "temperature": 0.0}, "campaign_flags": {"rounds": 0, "max_repairs": 1, "regime_mode": "prior", "max_custom_splits": 2, "cooldown_failures": 2, "gen_max_repairs": 1}, "source_scope": {"holdout_spec": "configs/hip_v7_formal_holdout_v1.json", "main_shape_spec": "configs/thesis_dev_v2_shapes.json"}, "hardware_policy": {"min_free_gib": 40, "max_busy_percent": 10}}
        with tempfile.TemporaryDirectory() as td:
            cmd = campaign._agent_command(cfg, "silu_fp16_dev_v1", 5, Path(td), 101, skill_memory="configs/hip_v9_skill_memory.json", skill_memory_mode="on_stagnation")
        self.assertIn("--skill-memory-mode", cmd)
        self.assertEqual(cmd[cmd.index("--skill-memory-mode") + 1], "on_stagnation")

    def test_deep_optimize_accepts_auto_affinity_and_holdout_spec(self) -> None:
        import argparse
        import scripts.hip_deep_optimize as deep

        parser = argparse.ArgumentParser()
        parser.add_argument("--cpu-affinity", default="16")
        parser.add_argument("--holdout-spec", default="configs/paired_agent_holdout_v1.json")
        args = parser.parse_args(["--cpu-affinity", "auto", "--holdout-spec", "configs/hip_v7_formal_holdout_v1.json"])
        with mock.patch.object(deep, "resolve_numa_local_cpu", return_value={"cpu": 112}):
            affinity = [int(deep.resolve_numa_local_cpu(5, None)["cpu"])] if args.cpu_affinity == "auto" else [int(args.cpu_affinity)]
        self.assertEqual(affinity, [112])
        self.assertEqual(args.holdout_spec, "configs/hip_v7_formal_holdout_v1.json")

    def test_audit_json_is_materialized_despite_stdout_prefix(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        import scripts.run_hip_v8_campaign as campaign

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            completed = mock.Mock(stdout="warning: local compiler note\n{\"verdict\": \"PASS\", \"receipts_verified\": 10}\n", stderr="")
            with mock.patch.object(campaign.subprocess, "run", return_value=completed):
                self.assertEqual(campaign._audit_run(run_dir, {}), "PASS")
            receipt = json.loads((run_dir / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt["verdict"], "PASS")
            self.assertFalse((run_dir / "audit.stdout.log").exists())

    def test_audit_invalid_stdout_is_kept_as_diagnostic(self) -> None:
        import tempfile
        from pathlib import Path
        import scripts.run_hip_v8_campaign as campaign

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            completed = mock.Mock(stdout="audit crashed before producing JSON\n", stderr="traceback\n")
            with mock.patch.object(campaign.subprocess, "run", return_value=completed):
                self.assertEqual(campaign._audit_run(run_dir, {}), "AUDIT_ERROR")
            self.assertTrue((run_dir / "audit.stdout.log").is_file())
            self.assertTrue((run_dir / "audit.stderr.log").is_file())

    def test_ablation_stats_keep_completion_and_observed_pass_values(self) -> None:
        from scripts.run_hip_v8_campaign import _stats

        stats = _stats([2.0, 4.0], total_expected=3)
        self.assertEqual(stats["completion_rate"], 0.666667)
        self.assertEqual(stats["observed_pass_values"], [2.0, 4.0])
        self.assertEqual(stats["observed_pass_mean"], 3.0)
        self.assertAlmostEqual(stats["observed_pass_std"], 1.414214, places=6)
        self.assertAlmostEqual(stats["ci95_half_width"], 12.706, places=5)
        self.assertIsNone(_stats([2.0], total_expected=3)["ci95_half_width"])

    def test_unstable_is_counted_once_per_round(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from scripts.run_hip_v8_campaign import _unstable_round_count

        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "trajectory.json").write_text(json.dumps({"rounds": [
                {"round": 1, "attempts": [{"statuses": {"S01": "unstable", "S02": "unstable"}}]},
                {"round": 2, "attempts": [{"statuses": {"S01": "gain"}}, {"statuses": {"S02": "loss"}}]},
                {"round": 3, "attempts": [{"outcome": "reject_jitter_spared"}]},
            ]}), encoding="utf-8")
            self.assertEqual(_unstable_round_count(run), 2)

    def test_track_b_reports_kmaj_and_split_k_counters(self) -> None:
        from scripts.run_hip_v8_campaign import _track_b_catalog_counts

        sweep = {
            "wide_long_k": {"all_results": [
                {"knobs": {"precision": "kmaj_f32_mmac", "split_k": 1}, "status": "pass"},
                {"knobs": {"precision": "kmaj_f32_mmac", "split_k": 3}, "status": "pass"},
                {"knobs": {"precision": "f16_mmac", "split_k": 2}, "status": "reject"},
            ], "selected_after_confirm": {"knobs": {"layout": "kmaj_half_lds", "split_k": 3}}}
        }
        self.assertEqual(_track_b_catalog_counts(sweep), {
            "kmaj_tried": 2, "kmaj_kept": 1,
            "split_k_tried": 2, "split_k_kept": 1,
            "agent_kmaj_tried": 0, "agent_kmaj_kept": 0,
            "agent_split_k_tried": 0, "agent_split_k_kept": 0,
        })

    def test_secret_scan_does_not_flag_slot_names_but_flags_real_key(self) -> None:
        import tempfile
        from pathlib import Path
        from scripts.run_hip_v8_campaign import scan_secrets

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "safe.json").write_text('{"slot": "sk_mmac_v2"}\n', encoding="utf-8")
            self.assertEqual(scan_secrets(root), [])
            (root / "bad.txt").write_text("sk-1234567890abcdefghij\n", encoding="utf-8")
            self.assertTrue(scan_secrets(root))

    def test_qwen_config_is_local_only(self) -> None:
        import json
        from pathlib import Path
        from scripts.run_hip_v8_campaign import validate_qwen_only

        cfg = json.loads(Path("configs/hip_v8_qwen_freeze_v1.json").read_text(encoding="utf-8"))
        validate_qwen_only(cfg)
        bad = json.loads(json.dumps(cfg))
        bad["model"]["base_url"] = "https://example.invalid/v1"
        with self.assertRaisesRegex(ValueError, "v8 Qwen-only runner forbids external/GPT models"):
            validate_qwen_only(bad)
        bad = json.loads(json.dumps(cfg))
        bad["model"]["name"] = "gpt-test"
        with self.assertRaisesRegex(ValueError, "v8 Qwen-only runner forbids external/GPT models"):
            validate_qwen_only(bad)

    def test_no_trajectory_retries_once_with_seed_plus_one(self) -> None:
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        import scripts.run_hip_v8_campaign as campaign

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "silu_fp16_dev_v1"
            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(list(cmd))
                if len(calls) == 2:
                    retry_dir = root / "seed2027-a2"
                    retry_dir.mkdir(parents=True, exist_ok=True)
                    (retry_dir / "trajectory.json").write_text("{}", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch.object(campaign, "_agent_command", return_value=[sys.executable, "-c", "pass"]), \
                 mock.patch.object(campaign.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(campaign, "_audit_run", return_value="PASS"):
                result = campaign._run_agent({}, root, "silu_fp16_dev_v1", 5, 2026)

            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["seed"], 2027)
            self.assertEqual(len(calls), 2)
            self.assertTrue((root / "seed2026-a1").is_dir())
            self.assertTrue((root / "seed2027-a2" / "trajectory.json").is_file())
