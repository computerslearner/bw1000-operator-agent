"""Transfer panel and compact study invariants. No device or network access."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.v3_model import accepted_choices
from optimization.shape_registry import load_shape_spec
from optimization.v3_policy import first_menu, strong_first
from optimization.v3_space import OPS, ROWS, options
from runner.contract import ROOT
from runner.task_registry import get_task_adapter
from scripts.prepare_projection_checkout import ORIGIN, derive, digest
from scripts.v3_compact_rule import winner


class Compact(unittest.TestCase):
    def test_halfmm_is_research_only(self):
        from agent.v3_qualify import conservative
        from optimization.v3_delivery import build

        self.assertEqual(conservative("halfmm_64_128_32"), "mmac_64_128_32")
        self.assertEqual(conservative("linear_64_128"), "linear_64_128")
        self.assertEqual(conservative("grouped_512_256", reduction_width=6144), "tiled_64_256")
        self.assertEqual(conservative("grouped_512_256", reduction_width=1024), "grouped_512_256")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch(
                "optimization.v3_delivery.dispatch", return_value=("M01", "halfmm_64_64_32", None)
            ):
                with self.assertRaisesRegex(ValueError, "research-only"):
                    build(root, "matmul_bias_silu_v1", 192, 1536, 512)
            (root / "mode.json").write_text('{"mode":"guarded"}')
            with self.assertRaisesRegex(ValueError, "qualified bundle"):
                build(root, "matmul_bias_silu_v1", 192, 1536, 512)

    def test_guarded_first_does_not_retry_failed_operands(self):
        from agent.v3_runtime import eligible

        task, sid = "matmul_bias_silu_v1", "M01"
        rejected = "halfmm_128_128_32"
        start = ["mmac_64_64_32", "base"]
        failure = {"implementations": {rejected: {"status": "numeric_or_runtime_failed"}}}
        with (
            patch("agent.v3_runtime.record", return_value=failure),
            patch("agent.v3_runtime.strong_first", return_value="halfmm_64_64_32"),
        ):
            choices, plan = eligible(None, task, sid, start, rejected)
            self.assertIn(plan, choices)
            self.assertNotEqual(plan, start[0])
            self.assertFalse(any(p.startswith("halfmm") for p in choices))
            failure["implementations"][rejected]["status"] = "valid"
            with self.assertRaises(ValueError):
                eligible(None, task, sid, start, rejected)

    def test_dispatch_rejects_arbitrary_manifest(self):
        from optimization.v3_delivery import dispatch

        with self.assertRaises(ValueError):
            dispatch(".", "matmul_v1", (128, 2048, 512), version="../other")

    def test_numeric_failure_excludes_operand_family_only_on_current_shape(self):
        from agent.v3_recovery import screened

        menu = {"halfmm_64_64_32": "a", "halfmm_128_128_32": "b", "mmac_128_64_32": "c"}
        with patch("agent.v3_recovery.first_menu", side_effect=lambda *args: menu.copy()):
            args = ("matmul_bias_silu_v1", "M01", ["mmac_64_64_32", "id"], "halfmm_128_128_32")
            self.assertEqual(set(screened(*args, "numeric_or_runtime_failed")), {"mmac_128_64_32"})
            self.assertEqual(
                set(screened(*args, "compile_failed")), {"halfmm_64_64_32", "mmac_128_64_32"}
            )
            self.assertEqual(screened(*args[:3], None, "invalid_choice"), menu)

    def test_no_request_for_single_option(self):
        from scripts.v3_compact_rule import schedule

        task = "rmsnorm_v1"
        start = ["row_128", "base"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hardware.json").write_text('{"hip_properties":{"compute_units":80}}')
            with (
                patch(
                    "scripts.v3_compact_rule.propose", side_effect=AssertionError("unexpected dispatch")
                ),
                patch("scripts.v3_compact_rule.register", return_value="id"),
            ):
                intents, job = schedule(root, {task: {"L04": start}})
                self.assertTrue(intents[task]["L04"]["singleton"])
                self.assertEqual(len(job[task]["L04"]["pairs"]), 1)

    def test_rule_only_no_model_even_if_ambiguous(self):
        from scripts.v3_compact_rule import schedule

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "hardware.json").write_text('{"hip_properties":{"compute_units":80}}')
            with (
                patch(
                    "scripts.v3_compact_rule.propose", side_effect=AssertionError("unexpected dispatch")
                ),
                patch("scripts.v3_compact_rule.register", return_value="id"),
            ):
                intents, _ = schedule(
                    root, {"matmul_v1": {"M02": ["mmac_128_128_32", "base"]}}, rule_only=True
                )
                item = intents["matmul_v1"]["M02"]
                self.assertNotIn("model", item)
                self.assertEqual(item["strong"][0], "mmac_64_64_32")

    def test_holdout_disjoint_and_frozen(self):
        spec = load_shape_spec(ROOT / "configs/v3_transfer_shapes.json")
        self.assertEqual(set(OPS), {t["task_key"] for t in spec["tasks"]})
        for task in spec["tasks"]:
            key = task["task_key"]
            old = load_shape_spec(ROOT / "configs/thesis_dev_v2_shapes.json")
            known = next(t["shapes"] for t in old["tasks"] if t["task_key"] == key)
            new = {tuple(s["values"]) for s in task["shapes"]}
            self.assertEqual(len(new), 10)
            self.assertFalse(new.intersection(tuple(s["values"]) for s in known))
            for a, b in zip(known, task["shapes"]):
                for field in ("dtype", "axes", "layout", "shape_id", "bucket"):
                    self.assertEqual(a[field], b[field])

    def test_contract_identity(self):
        adapter = get_task_adapter("matmul_v1")
        self.assertNotEqual(
            adapter.contract_hash("configs/v3_transfer_shapes.json"),
            adapter.contract_hash("configs/thesis_dev_v2_shapes.json"),
        )
        for path in [
            "configs/unknown.json",
            "tasks/v3_transfer_shapes.json",
            "configs/nested/v3_transfer_shapes.json",
        ]:
            with self.assertRaises(ValueError):
                adapter._shape_spec_path(path)

    def test_rule_always_spends_one_distinct_opportunity(self):
        for t, rows in ROWS.items():
            for s in rows:
                for p in options(t, s):
                    a = [p, "id"]
                    r = strong_first(t, s, a)
                    self.assertNotEqual(p, r)
                    self.assertIn(r, first_menu(t, s, a))
                    if t.startswith("matmul") and "mmac_64_64_32" in first_menu(t, s, a):
                        self.assertNotIn("scalar_64", first_menu(t, s, a))

    def test_compact_fails_closed(self):
        menu = {"S01": {"a": ""}, "S02": {"b": ""}}
        self.assertEqual(accepted_choices({"S01": "a", "S02": "z"}, menu), {"S01": "a", "S02": None})
        self.assertEqual(accepted_choices(None, menu), {"S01": None, "S02": None})

    def test_retain_on_uncertainty(self):
        a, b = ["old", "1"], ["new", "2"]
        for outcome in (
            "unstable",
            "numeric_or_runtime_failed",
            "compile_failed",
            "flat",
            "loss",
            "same_hip",
            "confirmed",
        ):
            with patch("scripts.v3_compact_rule.compare", return_value={"outcome": outcome}) as compare:
                self.assertEqual(
                    winner(None, "final", "t", "s", a, b), b if outcome == "confirmed" else a
                )
                self.assertEqual(winner(None, "search", "t", "s", a, None), a)
                self.assertEqual(compare.call_count, 1)

    def test_transfer_in_fresh_interpreter(self):
        code = """
from optimization.v3_space import ROWS,source,options,geometry
from optimization.v3_policy import strong_first,first_menu
from agent.v3_model import COMPACT_CONFIG
assert COMPACT_CONFIG['model']['max_tokens']==256
count=0
for task,shapes in ROWS.items():
    for s in shapes:
        for p in options(task,s):
            code=source(task,s,p)
            assert strong_first(task,s,[p,'test']) in first_menu(task,s,[p,'test'])
            if p.startswith('halfmm'):
                base=p.replace('halfmm','mmac')
                assert geometry(task,s,base)==geometry(task,s,p)
                assert code.count('T.alloc_fragment((bm,bn),"float32")')==2
                assert code.count('a = T.alloc_fragment((bm,bk),"float16")')==2
                assert code.count('b = T.alloc_fragment((bk,bn),"float16")')==2
                assert code.count('c = T.Cast("float16",acc[i,j])')==2
                assert code.count('d = T.Cast("float16", T.Cast("float32", c) + T.Cast("float32", Bias[bx*bn+j]))')==2
                assert '__builtin_amdgcn_mmac_f32_16x16x16f16' in code
            count+=1
assert count==655
"""
        subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=ROOT,
            env=dict(os.environ, HLK_V3_PANEL="transfer"),
            check=True,
            timeout=60,
        )

    def test_projection_rebinding_verifies_source(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            src, dst = base / "from", base / "to"
            rel = "configs/matmul_bias_silu_public_tail_v1.json"
            for root, value in ((src, "before"), (dst, "after")):
                (root / "configs").mkdir(parents=True)
                (root / rel).write_text(value)
            original = dict(path=ORIGIN + rel, sha256=digest(src / rel))
            moved = derive([original], src, dst)[0]
            self.assertEqual(moved, dict(path=str(dst / rel), sha256=digest(dst / rel)))
            self.assertEqual(original["path"], ORIGIN + rel)
            with self.assertRaises(ValueError):
                derive(dict(original, sha256="0" * 64), src, dst)
            archived = dict(path=ORIGIN + "results/run.json", sha256="unchanged")
            self.assertEqual(derive(archived, src, dst), archived)
