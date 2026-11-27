import copy
import unittest

import test_profile
from agent.feedback import profile_facts
from runner.profile import analyze_trace


class SourceObservationTests(unittest.TestCase):
    def test_repeated_kernel_names_can_be_attributed_by_stable_launch_order(self):
        original = test_profile.ProfileAnalysisTests()
        metadata = original.metadata()
        doc = original.document()
        kernels = [event for event in doc["traceEvents"] if event.get("name") == "main_kernel"]
        for event in kernels:
            extra = copy.deepcopy(event)
            for field in ("BeginNs", "EndNs"):
                extra["args"][field] = str(int(extra["args"][field]) + 500)
            doc["traceEvents"].append(extra)
        report = analyze_trace(doc, metadata)
        self.assertEqual(report["kernel_calls"], 4)
        self.assertEqual([stage["kernel"] for stage in report["observed_launch_sequence"]],
                         ["main_kernel", "main_kernel"])
        self.assertEqual([stage["launches"] for stage in report["observed_launch_sequence"]], [2, 2])
        self.assertIsNone(report["hardware_counters"]["occupancy"])

    def test_inconsistent_launch_order_does_not_get_stage_labels(self):
        original = test_profile.ProfileAnalysisTests()
        doc = original.document()
        kernel = next(event for event in doc["traceEvents"] if event.get("name") == "main_kernel")
        next_kernel = copy.deepcopy(kernel)
        next_kernel["name"] = "other_kernel"
        for field in ("BeginNs", "EndNs"):
            next_kernel["args"][field] = str(int(next_kernel["args"][field]) + 1)
        doc["traceEvents"].append(next_kernel)
        with self.assertRaises(ValueError):
            analyze_trace(doc, original.metadata())

    def test_bundle_feedback_requires_matching_binding_even_with_same_entry_hash(self):
        from test_agent_feedback import FeedbackTests
        analysis, report = FeedbackTests().evidence()
        report.update(source_candidate_id="bundle", source_manifest_sha256="manifest")
        analysis["source_candidate_id"] = "other"
        analysis["source_manifest_sha256"] = "manifest"
        with self.assertRaisesRegex(ValueError, "bundle"):
            profile_facts(analysis, report, "path", "digest")
