"""Regression cases from the RMSNorm device trial, without loading HIP."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from agent.hip_forge_generation import (
    _public, generate, generation_prompt, materialize, numerical_contract, public_helpers, schema_for,
)
from agent.hip_forge_runtime import read, restore, sha, snapshot
from agent.hip_skeleton_agent import GateOutcome, LLMCallResult, validate_xgrammar_schema
from optimization.candidates import CandidateStore
from optimization.hip_multishape import initialize_portfolio_from_generated_hip, register_portfolio_bundle
from optimization.hip_safe_baseline import SPEC

from agent.hip_skeleton_agent import build_gen_coder_payload, materialize_generated_c0
from optimization.hip_seed_extractor import build_task_abi_contract
from optimization.hip_v7_preflight import preflight_hip_variant_v7, row_alignment_hazards


class GenerationContractTests(unittest.TestCase):
    def setUp(self):
        self.abi = build_task_abi_contract("rmsnorm_v1")
        self.shapes = [{"shape_id": sid, "values": v} for sid, v in
                       (("S01", [1, 128]), ("S02", [16, 256]), ("M01", [128, 1024]))]
        self.payload = build_gen_coder_payload(
            task_key=self.abi.task_key, required_symbol="demo", abi=self.abi, shapes=self.shapes)
        self.reply = dict(device_helpers="", kernel_body="if (threadIdx.x < HIP_DIM_N) output[0] = x[0];",
                          block_x=256, block_y=1, block_z=1, grid_x_expr="HIP_DIM_M",
                          grid_y_expr="1", grid_z_expr="1", shared_bytes_expr="0")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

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

    def test_body_boundary_and_schema(self):
        for mode in ("body", "raw"):
            for repair in (True, False):
                self.assertEqual(validate_xgrammar_schema(schema_for(mode, repair)), [])
        source = materialize(self.abi, self.reply, "body", "demo").hip_source
        self.assertEqual(source.count(self.abi.expected_signature("demo")), 1)
        for k, text in (("kernel_body", "} void other() {"), ("device_helpers", "__global__ void f(){}"),
                        ("device_helpers", "#define x output"), ("kernel_body", "/* } */ }{"),
                        ("shared_bytes_expr", ""), ("grid_x_expr", "  ")):
            with self.assertRaises(ValueError):
                materialize(self.abi, {**self.reply, k: text}, "body", "demo")

    def test_public_precision_constraints_and_safe_pragma(self):
        abi = build_task_abi_contract("reduce_sum_v1")
        data = numerical_contract(abi, SPEC)
        self.assertEqual(data["tolerance"], {"atol": 1e-5, "rtol": 1e-6})
        self.assertIn("TwoSum", data["reduction"])
        self.assertNotIn("Kahan", data["reduction"])
        self.assertNotIn("kahan", public_helpers(self.payload["helpers"], abi.task_key))
        self.assertIn("kahan", public_helpers(self.payload["helpers"], self.abi.task_key))
        self.assertIn("no comments", generation_prompt("body", False, abi.task_key))
        self.assertNotIn("__global__", str(data))
        source = {**self.reply, "kernel_body": "#pragma unroll 2\nfor(int i=0;i<2;++i) {}"}
        self.assertIn("#pragma unroll", materialize(self.abi, source, "body", "demo").hip_source)
        for bad in ("#pragma unroll\n#undef HIP_DIM_N", "#pragma other", "#pragma unroll 1;"):
            with self.assertRaises(ValueError):
                materialize(self.abi, {**self.reply, "kernel_body": bad}, "body", "demo")

    def test_precision_and_fragment_guidance_survives_restart_and_repair(self):
        for repair in (True, False):
            msg = generation_prompt("body", repair, "reduce_sum_v1")
            self.assertNotIn("<required_symbol>", msg)
            self.assertIn("kernel_body starts", msg)
            self.assertIn("rounding residuals", msg)
            self.assertNotIn("rounding residuals", generation_prompt("body", repair, "silu_fp16_dev_v1"))
            self.assertIn("<required_symbol>", generation_prompt("raw", repair, "reduce_sum_v1"))
            row = generation_prompt("body", repair, "softmax_v1")
            self.assertIn("independent rows", row)
            self.assertNotIn("threads_per_row", row)
            self.assertNotIn("independent rows", generation_prompt("body", repair, "matmul_v1"))
        failure = GateOutcome(False, "gate2_correctness", "L04/uniform-s12345: bad=1 max_err=2e-5")
        self.assertEqual(_public(failure)["diagnostic"], "L04/uniform: bad=1 max_err=2e-5")

    def test_static_and_dynamic_lds_are_additive(self):
        body = "__shared__ float smem_data[HIP_DIM_N]; __shared__ float smem_scratch[16];"
        rows = [{"shape_id": "L04", "values": [2048, 8192]}]
        for code, size, expected in ((body, "HIP_DIM_N*4+16*4", "SHARED_CAPACITY"),
                                     (body, "0", None),
                                     ("extern __shared__ float a[]; int n=HIP_DIM_N;", "0", "EMPTY_DYNAMIC_SHARED"),
                                     ("extern __shared__ float a[]; int n=HIP_DIM_N;", "HIP_DIM_N*4", None)):
            variant = materialize(self.abi, {**self.reply, "kernel_body": code, "shared_bytes_expr": size},
                                  "body", "demo")
            gate = preflight_hip_variant_v7(self.abi, variant, rows)
            self.assertEqual(gate.errors[0]["code"] if gate.errors else None, expected)

    def test_scalar_matmul_store_capacity_is_an_upper_bound(self):
        for key in ("matmul_v1", "matmul_bias_silu_v1"):
            abi = build_task_abi_contract(key)
            shapes = [{"shape_id": "small", "values": [64, 64, 64]}]
            def check(body, x=64):
                reply = dict(self.reply, kernel_body=body, block_x=x, grid_x_expr="ceildiv(HIP_DIM_M, 16)",
                             grid_y_expr="ceildiv(HIP_DIM_N, 16)")
                variant = materialize(abi, reply, "body", "coverage")
                return preflight_hip_variant_v7(abi, variant, shapes)

            store = "output[threadIdx.x] = a[threadIdx.x];"
            body = ("float s = 0.f; for(int k=0; k<HIP_DIM_K; ++k) { s += 1.f; }\n"
                    "if(threadIdx.x < HIP_DIM_M) { " + store + " }")
            gate = check(body)
            self.assertFalse(gate.passed)
            self.assertEqual(gate.errors[0]["code"], "INSUFFICIENT_OUTPUT_STORES")
            self.assertIn("1024 of 4096", gate.errors[0]["message"])
            # A loose bound is not a correctness verdict. Keep these for full validation.
            for candidate in (check(body, 256), check("for(int i=0;i<4;++i) { " + store + " }"),
                              check("for(int i=0;i<4;++i) " + store),
                              check("auto f = [&]() { " + store + " }; f();"),
                              check(store * 4)):
                self.assertNotIn("INSUFFICIENT_OUTPUT_STORES", {err["code"] for err in candidate.errors})

    def test_aligned_row_packet_exceeds_the_guarded_elements(self):
        abi = build_task_abi_contract("reduce_sum_v1")
        rows = [{"shape_id": "wide", "values": [256, 2048]}]
        body = """
        const int N = HIP_DIM_N;
        const __half* row_ptr = x + (long long)blockIdx.x * N;
        int i = threadIdx.x * 4;
        for (; i + 3 < N; i += 256 * 4) {
            uint4 packed = *reinterpret_cast<const uint4*>(row_ptr + i);
        }
        """
        v = materialize(abi, dict(self.reply, kernel_body=body), "body", "packet")
        gate = preflight_hip_variant_v7(abi, v, rows)
        self.assertFalse(gate.passed)
        self.assertEqual(gate.errors[0]["code"], "ROW_VECTOR_SPAN")
        self.assertIn("8 FP16", gate.errors[0]["message"])
        self.assertIn("4 FP16", gate.errors[0]["message"])
        self.assertTrue(row_alignment_hazards(abi, body.replace("i + 3", "i"), rows))
        safe = body.replace("* 4", "* 8").replace("i + 3", "i + 7")
        for other in (safe, body.replace("uint4", "uint2"),
                      body.replace("uint4 packed", "if (i + 7 >= N) break; uint4 packed"),
                      body.replace("row_ptr + i", "&local_packet"),
                      body.replace("i + 3 < N", "i + 3 < limit")):
            self.assertFalse(row_alignment_hazards(abi, other, rows))

    def test_packet_count_must_use_the_actual_width_on_aligned_rows(self):
        abi = build_task_abi_contract("reduce_sum_v1")
        body = """
        const __half* row_ptr = x + (long long)row * HIP_DIM_N;
        if (hlk_is_aligned16(row_ptr)) {
            const int vec_count = HIP_DIM_N / 4;
            const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
            for (int i = tid; i < vec_count; i += block_size) {
                uint4 v = vec_ptr[i];
            }
        }"""
        rows = [{"shape_id": "wide", "values": [1024, 256]}]
        self.assertEqual([h["code"] for h in row_alignment_hazards(abi, body, rows)], ["ROW_VECTOR_SPAN"])
        self.assertFalse(row_alignment_hazards(abi, body.replace("/ 4", "/ 8"), rows))

    def test_odd_stride_vector_base_and_tail_are_independent(self):
        abi = build_task_abi_contract("softmax_v1")
        rows = [{"shape_id": "tail", "values": [257, 1003]}]
        prefix = """
        const int row = blockIdx.x;
        const int N = HIP_DIM_N;
        const __half* x0 = x + static_cast<size_t>(row) * static_cast<size_t>(HIP_DIM_N);
        __half* y0 = output + row * N;
        const int tail = N % 8;
        """
        vectors = """
        // hlk_is_aligned16(x0) is only a comment.
        const uint4* xv = reinterpret_cast<const uint4*>(x0);
        uint4* yv = reinterpret_cast<uint4*>(y0);
        yv[0] = xv[0];
        """
        variant = materialize(abi, dict(self.reply, kernel_body=prefix + vectors), "body", "unaligned")
        gate = preflight_hip_variant_v7(abi, variant, rows)
        self.assertFalse(gate.passed)
        self.assertEqual([e["code"] for e in gate.errors], ["ROW_VECTOR_ALIGNMENT"] * 2)
        self.assertIn("2006 bytes", gate.errors[0]["message"])
        for values in ([1, 1003], [257, 1000]):
            self.assertFalse(row_alignment_hazards(abi, prefix + vectors, [{"values": values}]))
        one = prefix + "if (hlk_is_aligned16(x0)) {" + vectors + "}"
        self.assertEqual(len(row_alignment_hazards(abi, one, rows)), 1)
        both = prefix + "if (hlk_is_aligned16(x0) && hlk_is_aligned16(y0)) {" + vectors + "}"
        self.assertFalse(row_alignment_hazards(abi, both, rows))
        inline = "const auto* p = reinterpret_cast<const __half2*>(x + row * HIP_DIM_N);"
        self.assertEqual(len(row_alignment_hazards(abi, inline, rows)), 1)
        packet = "uint4 local; const auto* p = reinterpret_cast<const __half2*>(&local);"
        self.assertFalse(row_alignment_hazards(abi, prefix + packet, rows))
        self.assertIn("alignment", numerical_contract(abi, SPEC)["row_access"])

    def test_full_source_uses_exact_types(self):
        raw = {k: v for k,v in self.reply.items() if k not in ("kernel_body", "device_helpers")}
        raw.update(symbol="demo", hip_source=self.abi.expected_signature("demo") + " {}")
        self.assertEqual(materialize(self.abi, raw, "raw", "demo").hip_source, raw["hip_source"])
        raw["hip_source"] = raw["hip_source"].replace("__half", "float")
        with self.assertRaisesRegex(ValueError, "pointer"):
            materialize(self.abi, raw, "raw", "demo")

    def run_chain(self, outcomes, *, fault=None, publish=True):
        transport, engine = Mock(), Mock(abi=self.abi, shape_spec=SPEC)
        engine.validate_generated_c0.side_effect = outcomes
        transport.invoke.side_effect = fault
        transport.invoke.return_value = LLMCallResult(self.reply, 3, 5, 1., "{}")
        full = Mock(return_value=({"candidate_id": "generated"}, GateOutcome(publish, "gate2_published", "invalid")))
        portfolio, record = generate(engine=engine, transport=transport, rows=self.shapes,
                                     out=self.folder / "run", full_check=full)
        self.assertEqual(record, read(self.folder / "run/generation.json"))
        for call in transport.invoke.call_args_list:
            self.assertNotIn("safe_baseline", json.dumps(call.kwargs["user_payload"]))
        return portfolio, record, transport.invoke.call_args_list

    def test_clean_restart_and_first_accepted_lock(self):
        err = GateOutcome(False, "gate1_compile", "/tmp/a.hip:1: error: broken")
        port, record, calls = self.run_chain([err, err, GateOutcome(True)])
        self.assertIsNotNone(port)
        self.assertTrue(record["autonomous"])
        self.assertEqual([x["kind"] for x in record["attempts"]], ["seed", "repair", "restart"])
        self.assertEqual(record["attempts"][1]["chain_stop"], "repeated_defect")
        self.assertIn("failing_launch", calls[1].kwargs["user_payload"])
        self.assertNotIn("failing_source", calls[2].kwargs["user_payload"])
        self.assertNotIn("broken", json.dumps(calls[2].kwargs["user_payload"]))

    def test_exhaustion_never_promotes_best_failed_draft(self):
        port, record, _ = self.run_chain([GateOutcome(False, "gate1_compile", str(i)) for i in range(5)])
        self.assertIsNone(port)
        self.assertFalse(record["autonomous"])
        self.assertEqual([x["kind"] for x in record["attempts"]], ["seed", "repair", "repair", "restart", "repair"])
        self.assertNotIn("candidate_id", record)

    def test_published_evaluation_is_required(self):
        port, record, _ = self.run_chain([GateOutcome(True)] * 5, publish=False)
        self.assertIsNone(port)
        self.assertEqual(record["attempts"][0]["stage"], "gate2_published")

    def test_service_error_and_truncation_are_not_code_failures(self):
        for fault, status in [(TimeoutError(), "service_error"), (ValueError("model_output_truncated"), "truncated")]:
            with self.subTest(status=status), TemporaryDirectory() as tmp:
                self.folder = Path(tmp)
                port, record, calls = self.run_chain([], fault=fault)
                self.assertIsNone(port)
                self.assertEqual(record["status"], status)
                self.assertEqual(len(calls), 1)
                self.assertIsNone(record["attempts"][0]["completion_tokens"])

    def test_charged_truncation_uses_only_the_existing_restart(self):
        engine = Mock(abi=self.abi, shape_spec=SPEC)
        def truncate(**kwargs):
            folder = kwargs["receipt_dir"]
            folder.mkdir(parents=True)
            state = dict(status="model_output_truncated", prompt_tokens=10,
                         completion_tokens=4096, finish_reason="length")
            (folder / "request-state.json").write_text(json.dumps(state))
            raise ValueError("model_output_truncated")
        transport = Mock()
        transport.invoke.side_effect = truncate
        portfolio, record = generate(engine=engine, transport=transport, rows=self.shapes,
                                     out=self.folder / "run", full_check=Mock())
        self.assertIsNone(portfolio)
        self.assertEqual([a["kind"] for a in record["attempts"]], ["seed", "restart"])
        self.assertEqual(record["attempts"][0]["chain_stop"], "charged_truncation")
        self.assertEqual(sum(a["completion_tokens"] for a in record["attempts"]), 8192)
        self.assertNotIn("failing_source", transport.invoke.call_args_list[-1].kwargs["user_payload"])
        engine.validate_generated_c0.assert_not_called()

    def test_snapshot_read_only_and_context_bound(self):
        store = CandidateStore(self.folder / "bundles")
        v = materialize(self.abi, self.reply, "body", "demo")
        port = initialize_portfolio_from_generated_hip(self.abi.task_key, self.abi, v)
        bundle = register_portfolio_bundle(store, port, shape_spec=SPEC)
        path = self.folder / "C0.json"
        context = {"task_key": port.task_key, "pci": "device", "seed": 3}
        report = self.folder / "report.json"
        report.write_text("{}")
        receipt = {"report": str(report), "report_sha256": sha(report), "candidate_id": bundle.id,
                   "status": "provisional_pass", "pci": "device"}
        snapshot(port, store, path, receipt=receipt, context=context)
        saved = sha(path)
        self.assertEqual(restore(path, store, context=context)[0], port)
        with self.assertRaises(FileExistsError):
            snapshot(port, store, path, receipt=receipt, context=context)
        self.assertEqual(sha(path), saved)
        with self.assertRaisesRegex(ValueError, "identity"):
            restore(path, store, context={**context, "seed": 10})
        report.write_text("changed")
        with self.assertRaisesRegex(ValueError, "evidence"):
            restore(path, store, context=context)
