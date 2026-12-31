"""Regression cases from the RMSNorm device trial, without loading HIP."""
import unittest

from agent.hip_skeleton_agent import build_gen_coder_payload, materialize_generated_c0
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_v7_preflight import preflight_hip_variant_v7


class GenerationContractTests(unittest.TestCase):
    def setUp(self):
        self.abi = build_task_abi_contract("rmsnorm_v1")
        self.shapes = [{"shape_id": sid, "values": v} for sid, v in
                       (("S01", [1, 128]), ("S02", [16, 256]), ("M01", [128, 1024]))]
        self.payload = build_gen_coder_payload(
            task_key=self.abi.task_key, required_symbol="demo", abi=self.abi, shapes=self.shapes)

    def check(self, body, shapes=None):
        src = "#define BLOCK_SIZE 256\n" + self.abi.expected_signature("demo") + "{\n" + body + "\n}"
        v, _ = materialize_generated_c0(required_symbol="demo", response={"hip_source": src, "block_x": 256})
        return preflight_hip_variant_v7(self.abi, v, shapes or self.shapes)

    def test_wide_row_does_not_fit_a_block_sized_buffer(self):
        body = """
        __shared__ float s_row[BLOCK_SIZE];
        const int tid = threadIdx.x;
        for (int i = tid; i < HIP_DIM_N; i += BLOCK_SIZE) {
            s_row[i] = hlk_f16_to_f32(x[i]);
        }"""
        self.assertTrue(self.check(body, self.shapes[:2]).passed)
        for code in (body, "const int N = HIP_DIM_N;\n" + body.replace("HIP_DIM_N", "N"),
                     body.replace("s_row[BLOCK_SIZE]", "s_row[256]")):
            result = self.check(code)
            self.assertFalse(result.passed)
            self.assertEqual(result.errors[0]["code"], "SHARED_AXIS_OVERFLOW")
            self.assertIn("M01", result.errors[0]["message"])
        for code in (body.replace("s_row[i]", "s_row[tid]"),
                     body.replace("s_row[BLOCK_SIZE]", "s_row[HIP_DIM_N]")):
            self.assertTrue(self.check(code).passed)

    def test_exact_signature_and_launch(self):
        self.assertEqual(self.payload["required_signature"], self.abi.expected_signature("demo"))
        self.assertIn("void hlk_kahan_add_f32", self.payload["helpers"])
        for invalid in ({"block_x": 0}, {"block_z": False}, {"symbol": "changed"}):
            with self.assertRaises(ValueError):
                materialize_generated_c0(required_symbol="demo", response={"hip_source": "{}", **invalid})
