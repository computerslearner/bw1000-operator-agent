"""Test real schemas and candidate materialization, including rejected handoffs."""
from copy import deepcopy
from dataclasses import replace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent.hip_forge_actions import actions, catalog, materialize_action, proposal_schema
from agent.hip_forge_generation import digest, save, check_body_precision
from agent.hip_forge_schedule import Ledger, Limits
from agent.hip_forge_roles import ModelFailure, invoke, prior_summary
from runner.compiler import _metadata
from agent.hip_forge_roles import binding, repair_binding, verify_binding
from optimization.hip_geometry_routing import variant_for
from optimization.hip_gfx936_library import SKELETON_CATALOG, extract_slots
from agent.hip_forge_search import pilot_actions
from optimization.hip_safe_baseline import build_safe_portfolio


class ReceiptTests(unittest.TestCase):
    def test_failed_choices_expose_stage_and_knobs_only(self):
        attempt = dict(stage="gate2_published", knobs={"vec_width": 2}, source="text", ticket="old")
        record = dict(attempts=[attempt, {"role": "debugger"}], parent_id="parent", decision="old")
        self.assertEqual(prior_summary(record), {"parent_id": "parent", "rejected_configurations": [
            {"stage": "gate2_published", "knobs": {"vec_width": 2}}]})

    def test_charged_truncation_and_unavailable_service(self):
        with TemporaryDirectory() as directory:
            b = Ledger(Limits(1, 5, 20000, 600, 60, 120, 100, 260))
            transport = Mock()
            for category in ("truncated", "service_error"):
                folder = Path(directory) / category
                if category == "truncated":
                    save(folder / "request-state.json", {"prompt_tokens": 123, "completion_tokens": 100})
                    transport.invoke.side_effect = ValueError("truncated")
                else:
                    transport.invoke.side_effect = RuntimeError("down")
                with self.assertRaisesRegex(ModelFailure, category):
                    invoke(transport, b, role="coder", prompt="test", payload={}, spec={},
                           folder=folder, limit=100, model="test")
                self.assertEqual(b.unknown, category == "service_error")
            self.assertEqual((b.requests, b.tokens), (2, 223))

    def test_static_resource_ownership(self):
        raw = b"\x7fELF\x02\x01"
        text = b".name: foo\n.vgpr_count: 21\n.wavefront_size: 64\namdhsa.target: gfx936"
        with patch("runner.compiler.subprocess.run", return_value=Mock(stdout=text)):
            data = _metadata(raw, "foo", reader=__file__)
            self.assertEqual(data, {"vgpr_count": 21, "wavefront_size": 64})
            self.assertIsNone(_metadata(raw, "bar", reader=__file__))


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.p = build_safe_portfolio("softmax_v1")
        self.rid = rid = "wide_aligned"
        h = variant_for(self.p, rid).source_sha256
        ctx = {"task_key": self.p.task_key, "task_hash": self.p.task_hash, "pci": "pci",
               "model": "qwen", "seed": 1, "arm": "K", "run_id": "unique"}
        receipt = {"pci": "pci", "candidate_id": "A", "input_hash": "I",
                   "report_sha256": "R", "environment_id": "E"}
        self.mech = "catalog/cache_mode=two_pass"
        group = {"evidence": digest(dict(parent="A", source=h, report="R", group=rid, details=[])),
                 "details": [], "mechanisms": [self.mech]}
        self.args = dict(context=ctx, current=self.p, receipt=receipt, turn=1,
                         offer={"route": digest(self.p.to_summary_dict()), "budget": {"requests": 3},
                                "groups": {rid: group}},
                         decision={"choice": rid + "::" + self.mech, "hypothesis": "fewer live values",
                                   "falsifier": "same spill count or latency"})
        self.lock = binding(**self.args)

    def test_mismatched_context_route_and_group(self):
        self.assertTrue(verify_binding(self.lock, **self.args))
        with self.assertRaisesRegex(ValueError, "redirected"):
            verify_binding(self.lock, **self.args, target="tall_narrow")
        for key, sub in (("context", "seed"), ("context", "model"), ("context", "arm"),
                         ("context", "task_key"), ("context", "pci"), ("context", "run_id"),
                         ("receipt", "candidate_id"), ("receipt", "input_hash"),
                         ("decision", "hypothesis"), ("offer", "budget")):
            x = deepcopy(self.args)
            x[key][sub] = "changed"
            with self.subTest(sub=sub), self.assertRaises(ValueError):
                verify_binding(self.lock, **x)
        x = deepcopy(self.args)
        x["offer"]["groups"][self.rid]["details"].append("elsewhere")
        with self.assertRaisesRegex(ValueError, "foreign evidence"):
            binding(**x)
        for modified in (replace(self.p, custom_splits=({"child_regime": "tail"},)),
                         self.p.with_variant(replace(variant_for(self.p, self.rid), regime_id=self.rid))):
            with self.assertRaises(ValueError):
                verify_binding(self.lock, **{**self.args, "current": modified})

    def test_debugger_has_no_performance_retry(self):
        failure = {"binding": digest(self.lock), "stage": "gate1_compile", "response": "draft",
                   "diagnostic": "error"}
        self.assertNotEqual(repair_binding(self.lock, failure, 1), repair_binding(self.lock, failure, 2))
        for x, n in (({"stage": "gate3"}, 1), ({"binding": "other"}, 1), ({}, 3)):
            with self.assertRaises(ValueError):
                repair_binding(self.lock, {**failure, **x}, n)

    def make(self, current, arm, mechanism, reply, slots=True):
        lock = {**self.lock, "mechanism": mechanism,
                "source": variant_for(current, self.rid).source_sha256}
        return materialize_action(current, lock, {"ticket": "tag", "steps": "a", "risk": "b", **reply},
                                  arm=arm, tag="tag", attempt=1, slots=slots)[0]

    def test_all_catalogs_hide_prior_results(self):
        for name in SKELETON_CATALOG:
            p = build_safe_portfolio(name)
            self.assertNotIn("hardware_notes", str(catalog(name)))
            for mechanisms in actions(p, "K").values():
                for mechanism in mechanisms:
                    self.assertTrue(mechanism.startswith("catalog/"))
                    self.assertNotIn("kernel_body", proposal_schema(name, mechanism, "tag")["properties"])
        self.assertEqual(catalog("reduce_sum_v1")["accum_mode"], ["fp32", "compensated_fp32"])

    def test_shared_scratch_and_precision_contract(self):
        first = "float m = hlk_block_max_f32(x, scratch);"
        second = "float s = hlk_block_sum_f32(y, scratch);"
        check_body_precision(first + "__syncthreads();" + second)
        check_body_precision(first + second.replace("scratch", "tmp"))
        for code in (first + second, first + "/* __syncthreads(); */" + second, "double x;",
                     "float x = hlk_wave64_sum_f64(y);"):
            with self.assertRaises(ValueError):
                check_body_precision(code)

    def test_k_major_is_a_catalog_action(self):
        for key in ("matmul_v1", "matmul_bias_silu_v1"):
            current = build_safe_portfolio(key)
            for pipe in ("kmajor_prefetch", "kmajor_double_buffer"):
                mech = "catalog/pipeline=" + pipe
                reply = dict(action="instantiate_skeleton", pipeline=pipe, bm=64, bn=64, bk=32,
                             wm=2, wn=2, group_m=4, kk_dbuf=1)
                rid = "wide_long_k"
                lock = {**self.lock, "mechanism": mech, "regime": rid,
                        "source": variant_for(current, rid).source_sha256}
                v, _ = materialize_action(current, lock, dict(ticket="t", steps="", risk="", **reply),
                                          arm="K", tag="t", attempt=1)
                self.assertFalse(v.launch_spec.workspace or v.launch_spec.extra_calls)
                self.assertIn("kmaj", v.primitive_id)
                self.assertNotIn("pad_a", proposal_schema(key, mech, "t")["properties"])

    def test_compensated_catalog_keeps_fp32(self):
        from optimization.hip_geometry_routing import group_shapes
        from optimization.hip_v7_preflight import preflight_hip_variant_v7
        current = build_safe_portfolio("reduce_sum_v1")
        for threads, rows, width in ((64, 8, 1), (128, 1, 2), (256, 1, 8)):
            v = self.make(current, "K", "catalog/accum_mode=compensated_fp32",
                          dict(action="instantiate_skeleton", accum_mode="compensated_fp32",
                               threads_per_row=threads, rows_per_block=rows, vec_width=width))
            self.assertNotIn("double", v.hip_source)
            self.assertNotIn("_f64", v.hip_source)
            self.assertTrue(preflight_hip_variant_v7(current.abi, v, group_shapes(current)[self.rid]).passed)

    def test_all_fields_and_mechanism_are_mandatory(self):
        reply = dict(action="instantiate_skeleton", cache_mode="two_pass", threads_per_row=64,
                     rows_per_block=2, vec_width=8)
        for change in ({"cache_mode": "half_regs"}, {"threads_per_row": 128}, {"ticket": "other"},
                       {"kernel_body": "bypass"}, {"vec_width": True}):
            with self.assertRaises(ValueError):
                self.make(self.p, "K", self.mech, {**reply, **change})
        v = self.make(self.p, "K", self.mech, reply)
        self.assertEqual(v.launch_spec.block, (128, 1, 1))
        self.assertEqual(v.parent_regime_source, "A")

    def test_core_slot_modifies_only_authorized_body(self):
        v = self.make(self.p, "M", "catalog/cache_mode=half_regs",
                      dict(action="instantiate_skeleton", cache_mode="half_regs",
                           threads_per_row=64, rows_per_block=2, vec_width=8))
        current = self.p.with_variant(v)
        menu = actions(current, "M")
        self.assertIn("custom_hip_patch", menu[self.rid])
        self.assertEqual(pilot_actions(menu, "rewrite")[self.rid], ["custom_hip_patch"])
        mechanism, = pilot_actions(menu, "slot")[self.rid]
        slot = mechanism.split("/")[1]
        original = extract_slots(v.hip_source)[slot]["body"]
        code = "// unchanged loop for a non-execution test\n" + original
        reply = {"action": "slot_patch", "slot_id": slot, "replacement_code": code}
        patched = self.make(current, "M", mechanism, reply)
        self.assertEqual(patched.hip_source, v.hip_source.replace(original, code))
        self.assertEqual(patched.launch_spec, v.launch_spec)
        for arm, allow in (("M", False), ("K", True)):
            with self.assertRaises(ValueError):
                self.make(current, arm, mechanism, reply, slots=allow)
        with self.assertRaises(ValueError):
            self.make(current, "S", mechanism, {**reply, "replacement_code": "} void more() {"})

    def test_no_silent_fallback_and_slots_derive_only_from_parent(self):
        custom = dict(action="custom_hip_patch", kernel_body="int i=threadIdx.x;", device_helpers="",
                      block_x=64, block_y=1, block_z=1, grid_x_expr="HIP_DIM_M", grid_y_expr="1",
                      grid_z_expr="1", shared_bytes_expr="0")
        for arm in ("S", "M", "F"):
            v = self.make(self.p, arm, "custom_hip_patch", custom, slots=False)
            self.assertIn(custom["kernel_body"], v.hip_source)
            self.assertEqual(v.primitive_id, "custom_hip_patch")
        with self.assertRaises(ValueError):
            self.make(self.p, "K", "custom_hip_patch", custom)
        v = self.make(self.p, "M", self.mech, dict(action="instantiate_skeleton", cache_mode="two_pass",
                                                   threads_per_row=64, rows_per_block=2, vec_width=8))
        current = self.p.with_variant(v)
        for p in (self.p, current):
            self.assertIn("custom_hip_patch", actions(p, "M", slots=False)[self.rid])
            self.assertFalse(any(k.startswith("slot") for k in actions(p, "K")[self.rid]))
            self.assertFalse(any(k.startswith("slot") for k in actions(p, "M", slots=False)[self.rid]))
