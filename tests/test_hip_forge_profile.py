from unittest import TestCase
from unittest.mock import patch
from optimization.hip_forge_profile import metrics, attach


class Dynamic(TestCase):
    def test_unknown_counters_and_actual_shape_binding(self):
        graph = {"calls": [{"symbol": "real", "block": [64, 1, 1], "grid": [2, 1, 1]}]}
        data = {"base": "kernel-name: real\nwork group size  64\ngrid size  128\nL2 cache hit rate  74.6%",
                "read": "", "write": ""}
        item = metrics(data, graph, (100, 200))
        self.assertIsNone(item["l1_stall_pct"])
        self.assertIsNone(item["measured_dram_bytes"])
        self.assertEqual(item["l2_hit_pct"], 74.6)
        graph["calls"][0]["symbol"] = "other"
        self.assertIsNone(metrics(data, graph, (100, 200)))
        graph["calls"][0].update(symbol="real", grid=[1, 1, 1])
        self.assertIsNone(metrics(data, graph, (100, 200)))

    def test_stale_profile_is_never_attached(self):
        receipt = {"report": "x", "pci": "device"}
        group = {"details": [{"shape": "S01"}]}
        offer = {"groups": {"one": group}}
        profile = dict(shape_id="S01", pci="device", metrics={"l2_hit_pct": 45}, graph="early",
                       candidate_id="first", report="receipt")
        with patch("optimization.hip_forge_profile.read"), patch(
                "optimization.hip_forge_profile.graph_map", return_value={"S01": {"graph_sha256": "current"}}):
            attach(offer, profile, receipt)
            self.assertNotIn("same_graph_initial_pmc", group)
            attach(offer, dict(profile, graph="current"), receipt)
            self.assertEqual(group["same_graph_initial_pmc"]["candidate_id"], "first")
