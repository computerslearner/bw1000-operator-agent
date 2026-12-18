import copy
import json
import unittest

from agent.controller_v2 import fingerprint
from agent.hardware_evidence import build_snapshot, snapshot_digest
from agent.mechanism_menu import menu_for
from agent.mechanism_selector import (SelectionError, build_request, inject_response,
                                       request_byte_comparison, run_offline_rounds,
                                       selection_schema)


CONFIG = {"name": "offline-selector-model", "max_tokens": 1024,
          "temperature": 0.0, "enable_thinking": False,
          "structured_output_transport": "response_format_v1"}


def snapshot(task, shape, dims):
    return build_snapshot(
        run_id="selector-run", pci="0000:86:00.0", image_digest="sha256:" + "d" * 64,
        model="BW1000", arch="gfx936", shape=shape, dims=dims, dtype="fp16",
        layout="contiguous", grid=[16, 16, 1], block=[128, 1, 1], tile=[64, 64, 32],
        elements_per_thread=8, dynamic_lds_bytes=32768,
        registers={"source": "prediction", "status": "predicted", "range": [32, 128]},
        occupancy={"source": "unavailable", "status": "unknown", "value": None},
        provenance={"evidence_paths": ["selector-fixture"],
                    "evidence_sha256": {"selector-fixture": "a" * 64}})


def semantic(task, dims):
    return {"task": task, "shape_spec": {"dims": list(dims)},
            "dtype": "fp16", "layout": "contiguous", "reduction_axis": "K"}


def parent(task, shape, dims, snap):
    contract = semantic(task, dims)
    return {"id": "F", "source_hash": "a" * 64,
            "semantic_contract_fingerprint": fingerprint(contract),
            "hardware_snapshot_digest": snapshot_digest(snap)}


class MechanismSelectorTests(unittest.TestCase):
    def test_request_is_response_format_v1_and_only_candidate_enum(self):
        menu = menu_for("matmul_v1", "L02", [1024, 1024, 1024])
        schema = selection_schema(menu)
        self.assertEqual(schema["required"], ["candidate_id"])
        self.assertEqual(set(schema["properties"]), {"candidate_id"})
        body = build_request(config=CONFIG, payload={"task": "matmul_v1"}, menu=menu)
        self.assertIn("response_format", body)
        self.assertNotIn("structured_outputs", body)
        self.assertEqual(body["response_format"]["type"], "json_schema")

    def test_injected_response_is_strict_and_never_retried(self):
        menu = menu_for("matmul_v1", "L02", [1024, 1024, 1024])
        cid = menu["candidates"][0]["candidate_id"]
        envelope = json.dumps({"model": CONFIG["name"], "choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({"candidate_id": cid})}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}).encode()
        self.assertEqual(inject_response(config=CONFIG, raw=envelope, expected_ids={cid}), {"candidate_id": cid})
        with self.assertRaisesRegex(SelectionError, "model_service_failure"):
            inject_response(config=CONFIG, raw=b"{}", expected_ids={cid}, http_status=500)
        with self.assertRaisesRegex(SelectionError, "model_rejected"):
            inject_response(config=CONFIG, raw=envelope, expected_ids={"other"})
        bad = json.dumps({"model": CONFIG["name"], "choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({"candidate_id": cid, "threads": 64})}}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}).encode()
        with self.assertRaisesRegex(SelectionError, "generation_schema_failure"):
            inject_response(config=CONFIG, raw=bad, expected_ids={cid})

    def test_layernorm_two_rounds_change_mechanism_after_degradation(self):
        task, shape, dims = "layernorm_compat_v1", "L02", [2048, 4096]
        menu = menu_for(task, shape, dims)
        responses = [{"candidate_id": next(c["candidate_id"] for c in menu["candidates"]
                                             if c["mechanism_id"] == "ln.vectorized_load")},
                     {"candidate_id": next(c["candidate_id"] for c in menu["candidates"]
                                             if c["mechanism_id"] == "ln.reduction_mapping")}]
        result = run_offline_rounds(
            config=CONFIG, task=task, shape_id=shape, dims=dims, dtype="fp16",
            bottleneck="row load latency", parent=parent(task, shape, dims, snapshot(task, shape, dims)),
            semantic_contract=semantic(task, dims), parent_schedule={"mechanism": "g0"},
            hardware_snapshot=snapshot(task, shape, dims), responses=responses,
            observations=[{"speedup": 0.40, "reference_iqr": 0.01},
                          {"speedup": 0.90, "reference_iqr": 0.01}], controller_revision="selector-test")
        self.assertEqual(result["model_requests"], 0)
        self.assertEqual(result["simulated_rounds"], 2)
        self.assertEqual([r["status"] for r in result["rounds"]], ["simulated_bound", "simulated_bound"])
        mechanisms = [r["binding"]["execution_schedule"]["mechanism"] for r in result["rounds"]]
        self.assertEqual(mechanisms, ["ln.vectorized_load", "ln.reduction_mapping"])
        self.assertTrue(all(r["simulated"] and not r["model_selected_real"] for r in result["rounds"]))
        self.assertEqual(result["stop_reason"], "budget_exhausted_parent_retained")
        self.assertFalse(result["compile_allowed"])
        self.assertEqual(result["device_runs"], 0)

    def test_matmul_qualified_round_stops_early_and_reduce_is_zero_round(self):
        task, shape, dims = "matmul_v1", "L02", [1024, 1024, 1024]
        menu = menu_for(task, shape, dims)
        cid = next(c["candidate_id"] for c in menu["candidates"] if c["mechanism_id"] == "mm.mma")
        result = run_offline_rounds(
            config=CONFIG, task=task, shape_id=shape, dims=dims, dtype="fp16",
            bottleneck="matrix instruction route", parent=parent(task, shape, dims, snapshot(task, shape, dims)),
            semantic_contract=semantic(task, dims), parent_schedule={"mechanism": "g0"},
            hardware_snapshot=snapshot(task, shape, dims), responses=[{"candidate_id": cid}, {"candidate_id": cid}],
            observations=[{"speedup": 1.05, "reference_iqr": 0.01}], controller_revision="selector-test")
        self.assertEqual(len(result["rounds"]), 1)
        self.assertEqual(result["stop_reason"], "qualified_early_stop")
        self.assertEqual(result["model_requests"], 0)
        self.assertEqual(result["simulated_rounds"], 1)
        reduce_result = run_offline_rounds(
            config=CONFIG, task="reduce_sum_v1", shape_id="L01", dims=[512, 4096], dtype="fp16",
            bottleneck="unknown", parent=parent("reduce_sum_v1", "L01", [512, 4096], snapshot("reduce_sum_v1", "L01", [512, 4096])),
            semantic_contract=semantic("reduce_sum_v1", [512, 4096]), parent_schedule={"mechanism": "g0"},
            hardware_snapshot=snapshot("reduce_sum_v1", "L01", [512, 4096]), responses=[], observations=[],
            controller_revision="selector-test")
        self.assertEqual(reduce_result["rounds"], [])
        self.assertEqual(reduce_result["model_requests"], 0)
        self.assertEqual(reduce_result["simulated_rounds"], 0)
        self.assertEqual(reduce_result["stop_reason"], "no_registered_feedback_response")

    def test_simulated_http_error_stops_without_retry(self):
        task, shape, dims = "layernorm_compat_v1", "L02", [2048, 4096]
        snap = snapshot(task, shape, dims)
        result = run_offline_rounds(
            config=CONFIG, task=task, shape_id=shape, dims=dims, dtype="fp16",
            bottleneck="unknown", parent=parent(task, shape, dims, snap),
            semantic_contract=semantic(task, dims), parent_schedule={"mechanism": "g0"},
            hardware_snapshot=snap, responses=[{"http_status": 500, "raw": b"server error"}],
            observations=[{"speedup": 0.5}], controller_revision="selector-test")
        self.assertEqual(len(result["rounds"]), 1)
        self.assertIn("model_service_failure", result["rounds"][0]["failure"])
        self.assertEqual(result["stop_reason"], "fail_closed_no_retry")
        self.assertEqual(result["model_requests"], 0)
        unknown = run_offline_rounds(
            config=CONFIG, task=task, shape_id=shape, dims=dims, dtype="fp16",
            bottleneck="unknown", parent=parent(task, shape, dims, snap),
            semantic_contract=semantic(task, dims), parent_schedule={"mechanism": "g0"},
            hardware_snapshot=snap, responses=[{"status": "unknown"}],
            observations=[{"speedup": 0.5}], controller_revision="selector-test")
        self.assertIn("unknown_response_outcome", unknown["rounds"][0]["failure"])
        self.assertEqual(unknown["stop_reason"], "fail_closed_no_retry")

    def test_request_byte_comparison_is_reproducible_and_non_performance(self):
        menu = menu_for("layernorm_compat_v1", "L02", [2048, 4096])
        payload = {"task": "layernorm_compat_v1", "shape": "L02", "choices": [menu["candidates"][0]["candidate_id"]]}
        first = request_byte_comparison(config=CONFIG, payload=payload, menu=menu)
        second = request_byte_comparison(config=CONFIG, payload=payload, menu=menu)
        self.assertEqual(first, second)
        self.assertTrue(first["old_response_format"] and first["new_response_format"])
        self.assertEqual(first["old_transport"], "response_format_v1")
        self.assertEqual(first["new_transport"], "response_format_v1")
        self.assertEqual(first["new_required_fields"], 1)
        self.assertFalse(first["token_and_latency_real"])
        self.assertFalse(first["performance_claim"])


if __name__ == "__main__":
    unittest.main()
