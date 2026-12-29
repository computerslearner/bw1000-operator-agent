import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_hip_v9_final_freeze import (
    DEFAULT_CONFIG, OPS, _model_command, build_protocol_record, holdout_rows,
    _audit_run, _has_pass_receipt, _redact_auth_headers, _run_one, load_json, scan_secrets, write_audit,
)


class HipV9FinalFreezeTests(unittest.TestCase):
    def test_config_is_exactly_dual_model_and_formal_false(self):
        cfg = load_json(DEFAULT_CONFIG)
        self.assertEqual(cfg["schema_version"], "hip-v9-final-freeze-v1")
        self.assertFalse(cfg["formal_performance_eligible"])
        self.assertEqual(len(cfg["operators"]), 10)
        self.assertEqual(cfg["models"]["qwen38"]["base_url"], "http://127.0.0.1:8003/v1")
        self.assertEqual(cfg["models"]["gpt62sol"]["wire_api"], "responses")
        self.assertEqual(cfg["campaign_flags"]["rounds"], 0)

    def test_protocol_record_contains_hashes_and_round_table(self):
        with tempfile.TemporaryDirectory() as td:
            record = build_protocol_record(DEFAULT_CONFIG, Path(td))
            self.assertEqual(record["adaptive_rounds_table"], {"3": 6, "4": 8, "5": 9, "6": 10})
            self.assertEqual(set(record["task_contract_hashes"]), set(OPS))
            self.assertTrue(record["protocol_sha256"])
            self.assertTrue((Path(td) / "protocol_record.json").is_file())

    def test_gpt_command_has_no_literal_secret(self):
        cfg = load_json(DEFAULT_CONFIG)
        with patch.dict(os.environ, {"HIP_V7_EXTRA_HEADER": "local-test-header"}, clear=False):
            cmd = _model_command("gpt62sol", "add_relu_fp16_v1", Path("/tmp/run"), 5, 2026, cfg)
        text = " ".join(cmd)
        self.assertIn("--api-key-env OPENAI_API_KEY", text)
        self.assertNotIn("OPENAI_API_KEY=", text)
        self.assertNotIn("sk-", text)
        self.assertNotIn("x-openai-actor-authorization", text.lower())

    def test_scan_secrets_has_no_false_positive_for_slot_names(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "receipt.json"
            p.write_text(json.dumps({"slot": "ELEMENTWISE_MAIN_LOOP", "mode": "on_stagnation"}), encoding="utf-8")
            self.assertEqual(scan_secrets(Path(td)), [])

    def test_audit_run_materializes_json_stdout(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "trajectory.json").write_text("{}", encoding="utf-8")
            payload = {"verdict": "PASS", "summary": {"geomean_opt_vs_pytorch": 2.0}}
            with patch("scripts.run_hip_v9_final_freeze.subprocess.run") as mocked:
                mocked.return_value.stdout = "diagnostic\n" + json.dumps(payload, indent=2) + "\n"
                mocked.return_value.returncode = 0
                result = _audit_run(run)
            self.assertEqual(result["verdict"], "PASS")
            self.assertEqual(json.loads((run / "audit.json").read_text())["verdict"], "PASS")

    def test_audit_run_without_trajectory_is_no_trajectory_and_no_receipt(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            result = _audit_run(run)
            self.assertEqual(result, {"verdict": "NO_TRAJECTORY"})
            self.assertFalse((run / "audit.json").exists())

    def test_has_pass_receipt_does_not_treat_no_audit_as_pass(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "audit.json").write_text(json.dumps({"verdict": "NO_AUDIT"}), encoding="utf-8")
            self.assertFalse(_has_pass_receipt(root))
            (root / "audit.json").write_text(json.dumps({"verdict": "PASS"}), encoding="utf-8")
            self.assertTrue(_has_pass_receipt(root))

    def test_existing_failed_a1_is_preserved_and_only_a2_runs(self):
        cfg = load_json(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            base = out / "qwen38_prior" / "reduce_sum_v1" / "seed2026-a1"
            base.mkdir(parents=True)
            with patch("scripts.run_hip_v9_final_freeze._audit_run", side_effect=[
                {"verdict": "NO_TRAJECTORY"}, {"verdict": "PASS"}
            ]) as audit, patch("scripts.run_hip_v9_final_freeze._model_command", return_value=["python", "-c", "pass"]) as command, patch("scripts.run_hip_v9_final_freeze.subprocess.run") as run, patch("scripts.run_hip_v9_final_freeze.scan_secrets", return_value=[]):
                run.return_value.returncode = 0
                result = _run_one("qwen38", "reduce_sum_v1", "qwen38_prior", out, cfg, 5)
            self.assertEqual(result.name, "seed2027-a2")
            self.assertTrue(base.is_dir())
            self.assertEqual(run.call_count, 1)
            self.assertEqual(command.call_args.args[4], 2027)
            self.assertEqual(audit.call_count, 2)

    def test_existing_failed_a2_is_not_run_again(self):
        cfg = load_json(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            base = out / "qwen38_prior" / "reduce_sum_v1" / "seed2026-a1"
            retry = out / "qwen38_prior" / "reduce_sum_v1" / "seed2027-a2"
            base.mkdir(parents=True)
            retry.mkdir(parents=True)
            with patch("scripts.run_hip_v9_final_freeze._audit_run", return_value={"verdict": "NO_TRAJECTORY"}), patch("scripts.run_hip_v9_final_freeze.subprocess.run") as run, patch("scripts.run_hip_v9_final_freeze.scan_secrets", return_value=[]):
                result = _run_one("qwen38", "reduce_sum_v1", "qwen38_prior", out, cfg, 5)
            self.assertEqual(result, retry)
            run.assert_not_called()

    def test_redact_auth_header_before_scan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "response.json"
            p.write_text('{"x-openai-actor-authorization":"local-image-extension"}', encoding="utf-8")
            _redact_auth_headers(root)
            self.assertEqual(scan_secrets(root), [])
            self.assertNotIn("x-openai-actor-authorization", p.read_text(encoding="utf-8").lower())

    def test_redact_token_like_receipt_value(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p = root / "response.json"
            p.write_text('{"value":"sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"}', encoding="utf-8")
            _redact_auth_headers(root)
            self.assertEqual(scan_secrets(root), [])

    def test_failed_zero_and_missing_attempts_do_not_enter_statistics(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            run = out / "qwen38_prior" / OPS[0] / "seed2027-a2"
            run.mkdir(parents=True)
            (run / "trajectory.json").write_text('{"summary":{"geomean_opt_vs_pytorch":0}}')
            (run / "audit.json").write_text('{"verdict":"GENERATION_FAILED"}')
            (out / "gpt62sol_prior" / OPS[0] / "seed2027-a2").mkdir(parents=True)
            result = write_audit(load_json(DEFAULT_CONFIG), out)
            model = result["models"]["qwen38"]
            self.assertIsNone(model["geomean_opt_vs_pytorch"])
            self.assertIsNone(model["observed_pass_mean"])
            self.assertEqual(model["below_1x"], 0)
            self.assertEqual(result["models"]["gpt62sol"]["operators"][OPS[0]]["verdict"], "NO_TRAJECTORY")

    def test_holdout_uses_independently_timed_candidates(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            hold = {"g0_metrics": {"H01": {"g0_median_us": 12}},
                    "opt_metrics": {"H01": {"g0_median_us": 4, "vs_g0_speedup": 1,
                                             "pytorch_median_us": 20, "vs_pytorch_speedup": 5}}}
            (run / "trajectory.json").write_text(json.dumps({"final_eval": {"holdout": hold}}))
            row, = holdout_rows(run, "model", "task")
            self.assertEqual((row["g0_median_us"], row["opt_median_us"], row["opt_vs_g0"]), (12, 4, 3))

    def test_audit_summary_has_twenty_holdout_rows(self):
        cfg = load_json(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            for model_stage in ("qwen38_prior", "gpt62sol_prior"):
                for op in OPS:
                    run = out / model_stage / op / "seed2026-a1"
                    run.mkdir(parents=True)
                    trajectory = {
                        "summary": {"geomean_opt_vs_pytorch": 2.0, "geomean_vs_g0": 1.5, "pass_1_5x_opt": 10},
                        "cost_ledger": {"total_requests": 1, "prompt_tokens": 1, "completion_tokens": 1},
                        "rounds": [],
                        "final_eval": {"holdout": {"opt_metrics": {
                            "H01": {"g0_median_us": 10.0, "opt_median_us": 5.0, "pytorch_median_us": 20.0, "vs_g0_speedup": 2.0, "vs_pytorch_speedup": 4.0},
                            "H02": {"g0_median_us": 12.0, "opt_median_us": 6.0, "pytorch_median_us": 24.0, "vs_g0_speedup": 2.0, "vs_pytorch_speedup": 4.0},
                        }}}
                    }
                    (run / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
                    (run / "audit.json").write_text(json.dumps({"verdict": "PASS", "summary": trajectory["summary"], "cost_ledger": trajectory["cost_ledger"]}), encoding="utf-8")
            summary = write_audit(cfg, out)
            self.assertEqual(len(summary["holdout_details"]), 40)
            self.assertFalse(summary["formal_performance_eligible"])
            self.assertEqual(summary["secret_scan_hits"], 0)


if __name__ == "__main__":
    unittest.main()
