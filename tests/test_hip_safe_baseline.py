"""Offline Q02 regression. No GPU, DTK, model service or historic G0 archive."""
import copy
from contextlib import nullcontext
import json
import os
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

from optimization.candidates import CandidateStore
from optimization.hip_compiler import MockHipccBackend, export_portfolio_device_package
from optimization.hip_live_runner import LiveBW1000EvaluatorBackend
from optimization.hip_multishape import register_portfolio_bundle
from optimization.hip_safe_baseline import (
    SAFE_BASELINE_BUILDERS, SPEC, build_safe_baseline_variant, build_safe_portfolio, tail_dims,
)
from optimization.hip_verifier import preflight_hip_variant
from optimization.shape_registry import load_shape_spec, task_shapes
from runner.compiler import build_shapes, load_candidate
from runner.task_registry import get_task_adapter
from runner.weekly import check_call, check_lifecycle, v2_lifecycle
from scripts import hip_safe_baseline as q02


PCI = "0000:9e:00.0"
PASS = "provisional_pass"


def fixture_report(record, report_dir):
    """A synthetic runner report for testing the receipt validator only."""
    adapter = get_task_adapter(record["task_key"])
    rows, policy = adapter.load_contract("all", shape_spec=SPEC)
    cases = [{**row, "status": PASS, "softmax_rows": {"passed": True},
              "residual_rounding": {"passed": True}} for row in rows]
    cases.append({**v2_lifecycle(adapter.task, SPEC), "pattern": "lifecycle", "status": PASS,
                  "same_input_addresses": True, "old_output_unchanged": True})
    builds = [dict(status="passed", launch_backend="prepared",
                   **({"N": r["values"][0]} if len(r["values"]) == 1 else {"shape": r["values"]}))
              for r in record["domain"]]
    port = build_safe_portfolio(record["task_key"])
    variant = port.variants["__default__"]
    generated = report_dir / "generated"
    generated.mkdir(exist_ok=True)
    for row, build in zip(record["domain"], builds):
        path = generated / (row["shape_id"] + ".hip")
        header = port.abi.render_abi_preamble(row["values"], variant.launch_spec.symbol)
        path.write_bytes((header + "\n" + variant.hip_source + "\n").encode())
        build["generated_source"] = str(path)
    return {
        "status": PASS, "is_fixture": False, "scope_selection": "all", "timing": {"status": "not_run"},
        "task_key": adapter.key, "task_hash": record["task_hash"],
        "source_candidate_id": record["candidate_id"], "source_manifest_sha256": record["manifest_sha256"],
        "shape_set_sha256": policy["shape_set_sha256"], "tolerance_record": policy["tolerance"],
        "device": {"pci_bus_id": PCI}, "precision_settings": {"mcpu": "gfx936"},
        "inputs": {"cases": {r["case_id"]: {"input_sha256": "a" * 64} for r in cases}},
        "compile": {"status": "passed", "shapes": builds}, "correctness": {"status": PASS, "cases": cases},
        "coverage": [dict(row, ordinary_cases=2, correctness_status=PASS) for row in record["domain"]],
        "run_id": "initial", "environment_id": "test", "runner_hash": "test", "runtime": {},
        "environment_current": {"hipcc_version": "test"},
    }


class SafetyTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "package"

    def test_all_ten_seal_reload_and_dispatch_without_g0(self):
        keys = {task["task_key"] for task in load_shape_spec()["tasks"]}
        self.assertEqual(set(SAFE_BASELINE_BUILDERS), keys)
        self.assertEqual(len(keys), 10)
        for key in sorted(keys):
            with self.subTest(key=key):
                folder = self.root / key
                record = q02.prepare(key, folder)
                portfolio, bundle, saved = q02.load_safe_bundle(folder, key)
                self.assertEqual(record, saved)
                self.assertFalse(record["ready"] or record["autonomous"])
                self.assertEqual((record["gate1"], record["gate2"]), ("not_run", "not_run"))
                self.assertEqual(portfolio.g0_candidate_id, "safe_baseline:" + key)
                self.assertEqual(list(portfolio.variants), ["__default__"])
                variant = portfolio.variants["__default__"]
                self.assertNotIn("double", variant.hip_source)
                self.assertNotIn("generated_c0", str(bundle.files))
                shapes = task_shapes(key)
                self.assertEqual(len(shapes), 10)
                gate = preflight_hip_variant(portfolio.abi, variant, shapes)
                self.assertTrue(gate.passed and not gate.warnings, gate.errors)
                self.assertIn("unseen_probe", gate.resolved_launches)
                self.assertEqual(len(gate.resolved_launches), 11)
                source = bundle.directory / "source"
                module = load_candidate(source / "generated.py", source_root=source)
                with patch("optimization.hip_compiler.build_live_hip_callable") as compile_hip:
                    for dims in [r["values"] for r in shapes] + [record["tail_dims"]]:
                        module.build(*dims)
                        args = compile_hip.call_args.kwargs
                        self.assertEqual(args["abi"], portfolio.abi)
                        self.assertEqual(args["hip_source"].strip(), variant.hip_source)
                        self.assertEqual(args["launch_spec"], variant.launch_spec)
                        launch = variant.launch_spec.resolve_for_dims(portfolio.abi.axes, dims, len(portfolio.abi.args))
                        if "K" in portfolio.abi.axes:
                            grid = [math.ceil(dims[1]/16), math.ceil(dims[0]/16), 1]
                        elif key == "swiglu_fp16_v1" or len(dims) == 1:
                            grid = [math.ceil(math.prod(dims)/256), 1, 1]
                        else:
                            grid = [dims[0], 1, 1]
                        self.assertEqual(launch["grid"], grid)
                        self.assertEqual(launch["block"], [256, 1, 1])
                q02.check_report(fixture_report(record, folder), record, PCI, folder)

    def test_exporter_uses_default_before_g0(self):
        portfolio = build_safe_portfolio("rmsnorm_v1")
        cases = {"3x259": {"shape": [3, 259], "io": [[[3, 259], "float16"], [[259], "float16"],
                                                   [[3, 259], "float16"]]}}
        compiler = MockHipccBackend()
        pkg, _ = export_portfolio_device_package(portfolio, cases, {}, self.root, compiler=compiler)
        self.assertEqual(len(compiler.calls), 1)
        self.assertEqual(pkg["cases"]["3x259"]["graph"]["calls"][0]["symbol"],
                         portfolio.variants["__default__"].launch_spec.symbol)
        with self.assertRaises(RuntimeError):
            export_portfolio_device_package(portfolio, cases, {}, self.root,
                                            compiler=MockHipccBackend(fail_if_contains="rsqrtf"))

    def test_wide_reduction_carries_fp32_residuals_through_the_tree(self):
        key = "reduce_sum_v1"
        record = q02.prepare(key, self.folder)
        port, _, _ = q02.load_safe_bundle(self.folder, key)
        source = port.variants["__default__"].hip_source
        self.assertNotIn("double", source)
        self.assertIn("errors[threadIdx.x + stride]", source)
        self.assertIn("smem[0] + errors[0]", source)
        self.assertEqual((record["tolerance"]["atol"], record["tolerance"]["rtol"]), (1e-5, 1e-6))
        self.assertIn([2048, 8192], [row["values"] for row in record["domain"]])

    def test_runner_snapshots_match_the_sealed_input_bytes(self):
        key = "rmsnorm_v1"
        record = q02.prepare(key, self.folder)
        _, bundle, _ = q02.load_safe_bundle(self.folder, key)
        entry = bundle.materialize(self.root / "worker")
        shapes = [tuple(r["values"]) for r in record["domain"]]
        with patch("optimization.hip_compiler.DTKHipccBackend", return_value=MockHipccBackend()), \
                patch("optimization.hip_compiler.LaunchGraph"), patch("optimization.hip_compiler.prepare_hip_launch"):
            _, builds = build_shapes(entry, shapes, {}, self.root / "generated", source_root=entry.parent)
        self.assertEqual(len(builds), 10)
        for build in builds:
            sid = next(r["shape_id"] for r in record["domain"] if r["values"] == build["shape"])
            source = Path(build["generated_source"]).read_bytes()
            self.assertEqual(q02.sha256(source), record["expected_source_sha256"][sid])

    def test_wrong_abi_and_bad_source_cannot_pass_gate0(self):
        key = "reduce_sum_v1"
        port = build_safe_portfolio(key)
        with self.assertRaises(ValueError):
            build_safe_baseline_variant(key, replace(port.abi, task_hash="0" * 64))
        with self.assertRaises(ValueError):
            build_safe_baseline_variant(key, port.abi, symbol="bad symbol")
        builder = SAFE_BASELINE_BUILDERS[key]
        def broken(symbol):
            source, spec = builder(symbol)
            return source.replace("output[row] =", "x[row] ="), spec
        with patch.dict(SAFE_BASELINE_BUILDERS, {key: broken}), self.assertRaisesRegex(ValueError, "CONST_INPUT"):
            build_safe_portfolio(key)

    def test_seal_detects_corrupt_or_replaced_source_and_rejects_reuse(self):
        key = "silu_fp16_dev_v1"
        record = q02.prepare(key, self.folder)
        with self.assertRaises(FileExistsError):
            q02.prepare(key, self.folder)
        with self.assertRaises(ValueError):
            q02.load_safe_bundle(self.folder, "rmsnorm_v1")
        portfolio, bundle, _ = q02.load_safe_bundle(self.folder, key)
        variant = portfolio.variants["__default__"]
        bad = replace(variant, hip_source=variant.hip_source.replace("expf(-v)", "expf(v)"))
        # A semantically wrong but syntactically valid candidate can have valid store hashes.
        self.assertTrue(preflight_hip_variant(portfolio.abi, bad, task_shapes(key)).passed)
        changed = replace(portfolio, variants={"__default__": bad})
        other = register_portfolio_bundle(CandidateStore(self.folder / "bundles"), changed, shape_spec=SPEC)
        path = self.folder / "baseline.json"
        original = path.read_bytes()
        path.write_text(json.dumps({**record, "candidate_id": other.id}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reviewed"):
            q02.load_safe_bundle(self.folder, key)
        path.write_bytes(original)
        (bundle.directory / "source/kernels/__default__.hip").write_text("broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash"):
            q02.load_safe_bundle(self.folder, key)

    def test_rejects_incomplete_or_wrong_receipts(self):
        record = q02.prepare("residual_rmsnorm_v1", self.folder)
        good = fixture_report(record, self.folder)
        for mutation in (
            lambda r: r["coverage"].pop(),
            lambda r: r["compile"]["shapes"][0].update(launch_backend="ctypes"),
            lambda r: r["correctness"]["cases"][0].update(residual_rounding={"passed": False}),
            lambda r: r["correctness"]["cases"][-1].update(old_output_unchanged=False),
            lambda r: r["correctness"]["cases"].append(r["correctness"]["cases"][0]),
            lambda r: r["correctness"]["cases"][0].update(status="numeric_fail"),
            lambda r: r["inputs"]["cases"].popitem(),
            lambda r: r.update(source_candidate_id="x"),
            lambda r: r["device"].update(pci_bus_id="other"),
        ):
            report = copy.deepcopy(good)
            mutation(report)
            with self.assertRaises(ValueError):
                q02.check_report(report, record, PCI, self.folder)
        Path(good["compile"]["shapes"][0]["generated_source"]).write_bytes(b"wrong translation unit")
        with self.assertRaisesRegex(ValueError, "compiled source differs"):
            q02.check_report(good, record, PCI, self.folder)

    def test_recheck_requires_a_new_run_of_the_same_package(self):
        key = "add_relu_fp16_v1"
        record = q02.prepare(key, self.folder)
        first = fixture_report(record, self.folder)
        for i, second in enumerate((first, dict(first, run_id="new", runtime={"torch": "other"}),
                                    dict(first, run_id="new"))):
            out = self.root / str(i)
            out.mkdir()
            evaluator = Mock(bound_pci=PCI)
            evaluator.run_evaluate_cli.side_effect = [(r, self.folder / "baseline.json") for r in (first, second)]
            with patch.object(q02, "CandidateStore", return_value=CandidateStore(self.folder / "bundles")), \
                    patch.object(q02, "_extra_checks", return_value={}):
                if i < 2:
                    with self.assertRaisesRegex(ValueError, "reload"):
                        q02._verify_twice(self.folder, out, record, evaluator)
                else:
                    self.assertEqual(len(q02._verify_twice(self.folder, out, record, evaluator)), 2)
            self.assertEqual(evaluator.run_evaluate_cli.call_count, 2)

    def test_input_guard_and_wrong_output_fail_on_cpu(self):
        task = get_task_adapter("rmsnorm_v1").task
        dims = tail_dims(build_safe_portfolio(task.key).abi)
        inputs = task.reference.make_inputs(dict(zip(task.dimensions, dims), pattern="uniform", seed=2026))
        def corrupt(x, gamma):
            result = task.reference.reference(x, gamma)
            x.zero_()
            return result
        for fn, status in [(corrupt, "interface_fail"), (lambda x, g: torch.zeros_like(x), "numeric_fail")]:
            self.assertEqual(check_call(task, fn, inputs, atol=task.atol, rtol=task.rtol)["status"], status)
        scratch = torch.empty_like(inputs[0])
        def reuse(x, gamma):
            return scratch.copy_(task.reference.reference(x, gamma))
        result = check_lifecycle(task, reuse, inputs, atol=task.atol, rtol=task.rtol)
        self.assertEqual(result["reason"], "old_output_overwritten")

    def test_offline_command_never_calls_the_device_path(self):
        with patch.object(q02, "verify_on_card") as live:
            q02.main(["--task", "rmsnorm_v1", "--out", str(self.folder)])
            live.assert_not_called()
        self.assertFalse((self.folder / "verification.json").exists())

    def test_simulated_busy_cards_preserve_every_sample_and_stop(self):
        key = "rmsnorm_v1"
        q02.prepare(key, self.folder)
        mapping = json.loads((q02.ROOT / "env/device_mapping.json").read_bytes())["devices"]
        rows = [{**card, "samples": [{"gpu_busy_percent": 80, "vram_total_bytes": 64 << 30,
                                      "vram_used_bytes": 0} for _ in range(5)]} for card in mapping]
        out = self.root / "simulated"
        with patch("optimization.hip_live_runner.subprocess.run", return_value=Mock(stdout=json.dumps(mapping))), \
                patch("optimization.hip_live_runner.scan", return_value=rows), \
                patch.object(q02, "_verify_twice") as launch, self.assertRaisesRegex(RuntimeError, "no card"):
            q02.verify_on_card(key, self.folder, out)
        launch.assert_not_called()
        selection = json.loads((out / "device-selection.json").read_bytes())
        self.assertEqual(selection["observations"], rows)
        self.assertIsNone(selection["selected"])
        self.assertFalse(json.loads((out / "verification.json").read_bytes())["ready"])

    def test_failed_runner_cannot_return_a_passing_report(self):
        backend = LiveBW1000EvaluatorBackend(task_key="rmsnorm_v1", env={},
                                           selected_card={"runtime_index": 7, "pci_bus_id": PCI})
        path = self.root / "report.json"
        path.write_text(json.dumps({"status": PASS}), encoding="utf-8")
        proc = Mock(stdout=json.dumps({"report": str(path)}), stderr="", returncode=1)
        with patch("optimization.hip_live_runner.subprocess.run", return_value=proc), \
                self.assertRaisesRegex(RuntimeError, "exited"):
            backend.run_evaluate_cli("test", self.root)

    def test_unavailable_requested_card_never_falls_back_to_a_busy_lane(self):
        record = q02.prepare("rmsnorm_v1", self.folder)
        out = self.root / "blocked"
        with patch("optimization.hip_live_runner.admit_bw1000_compute_card",
                   return_value=({"runtime_index": 7, "pci_bus_id": PCI}, {})) as admit, \
                patch("subprocess.run") as run, self.assertRaisesRegex(ValueError, "unavailable"):
            q02.verify_on_card(record["task_key"], self.folder, out, card_index=4)
        self.assertEqual(admit.call_args.kwargs["preferred_card"], 4)
        run.assert_not_called()
        self.assertFalse(json.loads((out / "verification.json").read_bytes())["ready"])

    def test_q02_sets_card_before_import_and_keeps_parent_mask(self):
        from optimization.hip_live_runner import build_bound_card_env
        key = "rmsnorm_v1"
        record = q02.prepare(key, self.folder)
        card = {"runtime_index": 7, "pci_bus_id": PCI}
        out = self.root / "check"
        def simulate_worker(cmd, **opts):
            self.assertEqual(opts["pass_fds"], (51,))
            self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], "5")
            self.assertEqual(opts["env"]["HIP_VISIBLE_DEVICES"], "7")
            self.assertTrue(opts["check"])
            request = json.loads(opts["input"])
            self.assertEqual(request["candidate_id"], record["candidate_id"])
            q02._save(out / "device-selection.json", {"selected": card})
            with patch.dict(os.environ, opts["env"], clear=True), \
                    patch("runner.device.verify_assigned_device", return_value={"pci_bus_id": PCI}), \
                    patch.object(q02, "_verify_twice") as run:
                q02._bound_verification(request)
                run.assert_called_once()
                self.assertEqual(run.call_args.args[-1].bound_pci, PCI)
                os.environ["HIP_VISIBLE_DEVICES"] = "4"
                with self.assertRaisesRegex(ValueError, "binding mismatch"):
                    q02._bound_verification(request)
            for name in ("initial", "reload"):
                (out / name).mkdir()
                q02._save(out / name / "checks.json", {"stage": name})
        with patch.dict(os.environ, HIP_VISIBLE_DEVICES="5"), \
                patch("optimization.hip_live_runner.admit_bw1000_compute_card",
                      return_value=(card, build_bound_card_env(card))), \
                patch("optimization.jobs.device_slot", return_value=nullcontext(51)), \
                patch("subprocess.run", side_effect=simulate_worker):
            q02.verify_on_card(key, self.folder, out)
            self.assertEqual(os.environ["HIP_VISIBLE_DEVICES"], "5")
        self.assertTrue(json.loads((out / "verification.json").read_bytes())["ready"])
