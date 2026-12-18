import copy
import unittest

from agent.hardware_evidence import build_snapshot
from agent.mechanism_menu import (bind_menu_candidate, catalog, menu_for,
                                   parse_model_selection, selection_schema,
                                   validate_menu_candidate)


class MechanismMenuTests(unittest.TestCase):
    def snapshot(self, task="matmul_v1", shape="L02", dims=None, family="BW1000", arch="gfx936"):
        dims = dims or [1024, 1024, 1024]
        snapshot = build_snapshot(
            run_id="menu-run", pci="0000:86:00.0", image_digest="sha256:" + "d" * 64,
            model="BW1000", arch=arch, shape=shape, dims=dims, dtype="fp16",
            layout="contiguous", grid=[16, 16, 1], block=[128, 1, 1], tile=[64, 64, 32],
            elements_per_thread=8, dynamic_lds_bytes=32768,
            registers={"source": "prediction", "status": "predicted", "range": [32, 128]},
            occupancy={"source": "unavailable", "status": "unknown", "value": None},
            provenance={"evidence_paths": ["menu-fixture"], "evidence_sha256": {"menu-fixture": "a" * 64}},
        )
        if family != "BW1000":
            snapshot["platform"]["family"] = family
        return snapshot

    def semantic(self, task="matmul_v1", dims=None):
        return {"task": task, "shape_spec": {"dims": dims or [1024, 1024, 1024]},
                "dtype": "fp16", "layout": "contiguous", "reduction_axis": None}

    def test_catalog_is_small_and_machine_readable(self):
        all_menus = catalog()
        self.assertEqual(set(all_menus), {"matmul_v1", "layernorm_compat_v1", "reduce_sum_v1"})
        self.assertLessEqual(max(len(menu["mechanisms"]) for task in all_menus.values() for menu in task.values()), 6)
        for task, shapes in all_menus.items():
            for menu in shapes.values():
                self.assertFalse(menu["compile_allowed"])
                self.assertEqual(menu["device_runs"], 0)
                self.assertEqual(len(menu["candidates"]), len({c["candidate_id"] for c in menu["candidates"]}))
                for mechanism in menu["mechanisms"]:
                    self.assertIn("mechanism_id", mechanism)
                    self.assertIn("shape_conditions", mechanism)
                    self.assertIn("parameter_ranges", mechanism)
                    self.assertEqual(mechanism["hardware_preconditions"]["family"], "BW1000")
                    self.assertEqual(mechanism["hardware_preconditions"]["arch"], "gfx936")
                    self.assertIn("template_entry", mechanism)
                    self.assertIn("known_failure_conditions", mechanism)
                    self.assertIn("evidence", mechanism)
                    self.assertIn("status", mechanism)

    def test_model_may_only_select_an_id(self):
        self.assertEqual(selection_schema()["oneOf"][0]["additionalProperties"], False)
        self.assertEqual(parse_model_selection({"mechanism_id": "mm.mma"}), {"mechanism_id": "mm.mma"})
        with self.assertRaisesRegex(ValueError, "exactly one ID field"):
            parse_model_selection({"mechanism_id": "mm.mma", "threads": 256})
        with self.assertRaisesRegex(ValueError, "only candidate_id or mechanism_id"):
            parse_model_selection({"threads": 256})

    def test_valid_selection_binds_offline_and_keeps_sources_separate(self):
        menu = menu_for("matmul_v1", "L02", [1024, 1024, 1024])
        result = bind_menu_candidate(
            task="matmul_v1", shape_id="L02", dims=[1024, 1024, 1024],
            selection={"mechanism_id": "mm.mma"}, hardware_snapshot=self.snapshot(),
            parent_id="F", parent_source_hash="a" * 64,
            semantic_contract=self.semantic(), parent_schedule={"mechanism": "g0", "threads": 64},
            controller_revision="menu-test-v1")
        self.assertEqual(result["status"], "bound_offline")
        self.assertEqual(result["generation_source"], "controller_generated")
        self.assertEqual(result["selection_source"], "model_selected")
        self.assertFalse(result["compile_allowed"])
        self.assertEqual(result["device_runs"], 0)
        self.assertEqual(result["lineage"]["parent_source_hash"], "a" * 64)
        self.assertEqual(result["hardware_evidence"]["device"]["pci"], "0000:86:00.0")
        self.assertEqual(len(result["semantic_contract_fingerprint"]), 64)
        self.assertEqual(len(result["execution_schedule_fingerprint"]), 64)
        self.assertEqual(result["hardware_snapshot_digest"].__len__(), 64)
        self.assertEqual(len(menu["candidates"]), 3)

    def test_reduce_sum_menu_is_catalogued_but_keeps_g0_only_policy(self):
        menu = menu_for("reduce_sum_v1", "L01", [512, 4096])
        self.assertFalse(menu["model_selection_allowed"])
        self.assertEqual(menu["selection_policy"], "g0_only_no_feedback")
        with self.assertRaisesRegex(ValueError, "no registered feedback"):
            bind_menu_candidate(
                task="reduce_sum_v1", shape_id="L01", dims=[512, 4096],
                selection={"mechanism_id": "rs.row_parallel"},
                hardware_snapshot=self.snapshot(shape="L01", dims=[512, 4096]),
                parent_id="G0", parent_source_hash="a" * 64,
                semantic_contract=self.semantic("reduce_sum_v1", [512, 4096]),
                parent_schedule={"mechanism": "g0"}, controller_revision="menu-test-v1")

    def test_duplicate_unknown_shape_and_parameter_rejections(self):
        with self.assertRaisesRegex(ValueError, "duplicate candidate"):
            bind_menu_candidate(
                task="matmul_v1", shape_id="L02", dims=[1024, 1024, 1024],
                selection={"mechanism_id": "mm.mma"}, hardware_snapshot=self.snapshot(),
                parent_id="F", parent_source_hash="a" * 64,
                semantic_contract=self.semantic(), parent_schedule={"g0": True},
                controller_revision="menu-test-v1", used_candidate_ids={menu_for("matmul_v1", "L02", [1024, 1024, 1024])["candidates"][0]["candidate_id"]})
        with self.assertRaisesRegex(ValueError, "unknown"):
            bind_menu_candidate(
                task="matmul_v1", shape_id="L02", dims=[1024, 1024, 1024],
                selection={"mechanism_id": "mm.unknown"}, hardware_snapshot=self.snapshot(),
                parent_id="F", parent_source_hash="a" * 64,
                semantic_contract=self.semantic(), parent_schedule={"g0": True},
                controller_revision="menu-test-v1")
        with self.assertRaisesRegex(ValueError, "shape"):
            menu_for("matmul_v1", "L02", [512, 4096])
        candidate = copy.deepcopy(menu_for("matmul_v1", "L02", [1024, 1024, 1024])["candidates"][0])
        candidate["parameters"]["block_m"] = 256
        with self.assertRaisesRegex(ValueError, "out of range"):
            validate_menu_candidate(candidate, menu=menu_for("matmul_v1", "L02", [1024, 1024, 1024]),
                                    hardware_snapshot=self.snapshot(), parent_source_hash="a" * 64)

    def test_wrong_hardware_and_incomplete_parent_are_fail_closed(self):
        menu = menu_for("layernorm_compat_v1", "L02", [2048, 4096])
        candidate = menu["candidates"][0]
        with self.assertRaisesRegex(ValueError, "CUDA|hardware family"):
            validate_menu_candidate(candidate, menu=menu,
                                    hardware_snapshot=self.snapshot(family="CUDA", dims=[2048, 4096]), parent_source_hash="a" * 64)
        with self.assertRaisesRegex(ValueError, "architecture"):
            validate_menu_candidate(candidate, menu=menu,
                                    hardware_snapshot=self.snapshot(arch="sm_90", dims=[2048, 4096]), parent_source_hash="a" * 64)
        with self.assertRaisesRegex(ValueError, "parent_source_hash"):
            validate_menu_candidate(candidate, menu=menu, hardware_snapshot=self.snapshot(dims=[2048, 4096]), parent_source_hash="bad")
        with self.assertRaisesRegex(ValueError, "semantic contract"):
            bind_menu_candidate(
                task="layernorm_compat_v1", shape_id="L02", dims=[2048, 4096],
                selection={"candidate_id": candidate["candidate_id"]}, hardware_snapshot=self.snapshot(dims=[2048, 4096]),
                parent_id="F", parent_source_hash="a" * 64, semantic_contract={},
                parent_schedule={"g0": True}, controller_revision="menu-test-v1")

    def test_seven_independent_admission_counterexamples(self):
        menu = menu_for("matmul_v1", "L02", [1024, 1024, 1024])
        candidate = menu["candidates"][0]
        base = dict(task="matmul_v1", shape_id="L02", dims=menu["dims"],
                    selection={"candidate_id": candidate["candidate_id"]},
                    hardware_snapshot=self.snapshot(), parent_id="F", parent_source_hash="a" * 64,
                    semantic_contract=self.semantic(), parent_schedule={"mechanism": "g0"},
                    controller_revision="test")
        changes = [
            ("device arch", lambda k: k["hardware_snapshot"]["device"].update(arch="gfx000")),
            ("LDS", lambda k: k["hardware_snapshot"]["launch"].update(dynamic_lds_bytes=65537)),
            ("dtype", lambda k: k["hardware_snapshot"]["workload"].update(dtype="fp64")),
            ("semantic task", lambda k: k["semantic_contract"].update(task="reduce_sum_v1")),
            ("parent schedule", lambda k: k.update(parent_schedule=candidate["execution_schedule"])),
            ("unverified", lambda k: k.update(selection={"mechanism_id": "mm.pipeline"})),
        ]
        for name, change in changes:
            with self.subTest(name=name):
                kwargs = copy.deepcopy(base)
                change(kwargs)
                with self.assertRaises(ValueError):
                    bind_menu_candidate(**kwargs)
        tampered = copy.deepcopy(candidate)
        tampered["parameters"]["block_m"] = 47
        fake_menu = copy.deepcopy(menu)
        fake_menu["candidates"][0] = tampered
        with self.assertRaisesRegex(ValueError, "canonical"):
            validate_menu_candidate(tampered, menu=fake_menu,
                                    hardware_snapshot=self.snapshot(), parent_source_hash="a" * 64)

    def test_offline_binding_never_fabricates_source_hash(self):
        result = bind_menu_candidate(
            task="matmul_v1", shape_id="L02", dims=[1024, 1024, 1024],
            selection={"mechanism_id": "mm.mma"}, hardware_snapshot=self.snapshot(),
            parent_id="F", parent_source_hash="a" * 64, semantic_contract=self.semantic(),
            parent_schedule={"g0": True}, controller_revision="test")
        self.assertIsNone(result["lineage"]["source_hash"])
        self.assertFalse(result["source_materialized"])


if __name__ == "__main__":
    unittest.main()
