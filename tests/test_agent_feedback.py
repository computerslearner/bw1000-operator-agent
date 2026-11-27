import copy
import unittest

from agent.feedback import profile_facts, feedback_view, diagnose


class FeedbackTests(unittest.TestCase):
    def evidence(self):
        report = {"candidate_id": "c1", "source_hash": "source", "task_hash": "task",
                  "environment_id": "env", "device": {"pci_bus_id": "card"},
                  "inputs": {"cases": {"R07-uniform-s2026": {"input_sha256": "input"}}}}
        analysis = {"status": "analyzed", "normal_benchmark": False, "shape_id": "R07",
                    "shape": [4, 16384], "implementation": "candidate", "source_hash": "source",
                    "input_sha256": "input", "profiled_calls": 20, "kernel_calls": 20,
                    "kernel_timing": {"median_us": 10.0}, "inter_kernel_gap_us": 40.0,
                    "launch_configurations": [{"total_blocks": 4, "threads_per_block": 128,
                                                 "dynamic_shared_bytes": 512}],
                    "hardware_counters": {"status": "not_collected", "occupancy": None}}
        return analysis, report

    def test_real_trace_fields_keep_units_scope_and_missing_counters(self):
        analysis, report = self.evidence()
        data = profile_facts(analysis, report, "profile/analysis.json", "digest")
        facts = {f["name"]: f for f in data["observations"]}
        self.assertEqual(facts["kernel_median_us"]["value"], 10)
        self.assertEqual(facts["kernel_median_us"]["scope"], "instrumented_kernel")
        self.assertIsNone(facts["occupancy"]["value"])
        self.assertTrue(facts["occupancy"]["missing_reason"])
        self.assertEqual(facts["inter_kernel_gap_us"]["scope"], "instrumented_trace")
        self.assertTrue(all(f["source_sha256"] == "digest" for f in facts.values()))

    def test_mismatched_source_input_or_reference_profile_is_rejected(self):
        for key, value in (("source_hash", "other"), ("input_sha256", "other"),
                           ("implementation", "reference"), ("normal_benchmark", True)):
            analysis, report = self.evidence()
            analysis[key] = value
            with self.assertRaises(ValueError):
                profile_facts(analysis, report, "path", "digest")

    def test_f0_cannot_leak_latency_ranking_or_performance_reason(self):
        rows = [{"candidate_id": "c1", "status": "provisional_pass", "correct": True,
                 "compile_status": "passed", "timing": {"R07": {"median_us": 9}},
                 "rank": 1, "reason": "faster", "profiles": [{"raw": "trace"}]}]
        view = feedback_view(rows, "F0")
        self.assertEqual(view, [{"candidate_id": "c1", "status": "provisional_pass",
                                "correct": True, "compile_status": "passed"}])
        self.assertNotIn("profiles", feedback_view(rows, "F1")[0])

    def test_raw_and_structured_profile_views_have_the_same_underlying_observation(self):
        a, r = self.evidence()
        facts = profile_facts(a, r, "path", "digest")
        rows = [{"candidate_id": "c1", "status": "pass", "correct": True,
                 "compile_status": "passed", "timing": {},
                 "profiles": [{"raw": a, "structured": facts}]}]
        self.assertEqual(feedback_view(rows, "F2")[0]["profiles"][0], a)
        self.assertEqual(feedback_view(rows, "F3")[0]["profiles"][0], facts)
        self.assertNotIn("hypotheses", facts)

    def test_diagnosis_does_not_invent_memory_or_compute_bottleneck(self):
        a, r = self.evidence()
        diagnostic = diagnose(profile_facts(a, r, "path", "digest"))
        self.assertEqual(diagnostic["bottleneck"], "unknown")
        self.assertIn("small_grid", str(diagnostic))
        self.assertIn("hardware_counters_missing", str(diagnostic))

    def test_compile_failure_details_survive_f0_without_performance_fields(self):
        row={'candidate_id':'bad','status':'compile_fail','correct':False,'compile_status':'failed',
             'failure':{'stage':'compile','message':'resource bound'},'timing':{'secret':1}}
        result=feedback_view([row],'F0')[0]
        self.assertEqual(result['failure']['message'],'resource bound')
        self.assertNotIn('timing',result)


if __name__ == "__main__":
    unittest.main()
