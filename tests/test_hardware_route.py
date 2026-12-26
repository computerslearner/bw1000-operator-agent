import unittest

from agent.operator_skills import hardware_route


class HardwareRouteTests(unittest.TestCase):
    def snapshot(self):
        return {
            "identity": {
                "arch": "gfx936:sramecc+:xnack-",
                "arch_family": "gfx936",
                "wavefront_size": 64,
                "compute_units": 80,
            },
            "limits": {
                "max_threads_per_block": 1024,
                "lds_bytes_per_block": 65536,
                "registers_per_block": 196608,
            },
            "kernel_dynamic": {
                "mmac_instructions": None,
                "occupancy": None,
                "dram_bytes": None,
            },
        }

    def test_matmul_selects_gfx936_isa_route_without_claiming_dynamic_use(self):
        route = hardware_route("matmul_v1", self.snapshot(), shape={"shape_id": "D05"})
        self.assertEqual(route["selected_route"], "isa_path")
        self.assertIn("isa_path", route["allowed_mechanisms"])
        self.assertIn("occupancy", route["unknown_dynamic_fields"])
        self.assertEqual(route["device_constraints"]["wavefront_size"], 64)

    def test_unknown_snapshot_does_not_invent_device_route(self):
        route = hardware_route("matmul_v1", None)
        self.assertEqual(route["status"], "hardware_unknown")
        self.assertEqual(route["selected_route"], "measurement")
        self.assertIsNone(route["device_constraints"]["lds_bytes_per_block"])

    def test_fused_families_expose_fusion_as_a_registered_mechanism(self):
        for task in ("swiglu_fp16_v1", "residual_rmsnorm_v1", "matmul_bias_silu_v1"):
            with self.subTest(task=task):
                self.assertIn("fusion", hardware_route(task, self.snapshot())["allowed_mechanisms"])


if __name__ == "__main__":
    unittest.main()
