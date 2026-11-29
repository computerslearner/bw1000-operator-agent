import tempfile
import unittest
from pathlib import Path

from analysis.lifecycle_report import ranking_diagnostics
from runner.process import save


class LifecycleReportTests(unittest.TestCase):
    def ordering(self, tied=False):
        items=[{"key":str(i),"plan":{"strategy":str(i%3)},
                "vectors":{"none":[3 if tied and i==4 else i]}} for i in range(5)]
        spec={"tasks":{"task":{"items":items}}}
        history=[{"key":str(i),"wall_us":2**i} for i in range(3)]
        replay={"rows":[{"task":"task","mode":"none","seed":17,"history":history}]}
        pool={"tasks":{"task":{str(i):{"wall_us":v} for i,v in enumerate([1,2,4,10,1])}}}
        return spec,pool,replay

    def test_ordering_audit_exposes_misprediction_without_using_future_outcomes_to_select(self):
        spec,pool,replay=self.ordering()
        first=ranking_diagnostics(spec,pool,replay)
        self.assertEqual(first["wrong_order_count"],1)
        self.assertEqual(first["contexts"][0]["next_key"],"3")
        pool["tasks"]["task"]["3"]["wall_us"]=0.5
        second=ranking_diagnostics(spec,pool,replay)
        self.assertEqual(second["wrong_order_count"],0)
        self.assertEqual(second["contexts"],first["contexts"])
        self.assertFalse(first["formal_significance"])

    def test_ordering_ties_are_distinct_from_wrong_predictions_and_prefixes_are_not_double_counted(self):
        spec,pool,replay=self.ordering(tied=True)
        replay["rows"]*=2
        result=ranking_diagnostics(spec,pool,replay)
        self.assertEqual(result["wrong_order_count"],0)
        self.assertEqual(result["unresolved_tie_count"],1)
        self.assertEqual(len(result["contexts"]),1)

    def test_cost_ledger_counts_outer_process_once_and_keeps_failed_work(self):
        from analysis.lifecycle_report import process_costs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"profiles/run/inner").mkdir(parents=True)
            (root/"standalone-pmc").mkdir()
            save(root/"profiles/run/process.json",{"seconds":10,"status":"passed"})
            save(root/"profiles/run/inner/process.json",{"seconds":8,"status":"passed"})
            save(root/"standalone-pmc/process.json",{"seconds":2,"status":"failed"})
            result=process_costs(root)
            self.assertEqual(result["total_process_seconds"],12)
            self.assertEqual(result["receipt_count"],2)
            self.assertEqual(result["nested_receipts_excluded"],1)
            self.assertEqual(result["groups"]["standalone-pmc"]["failed_processes"],1)

    def test_cost_ledger_includes_baseline_preparation_and_deduplicates_overlapping_roots(self):
        from analysis.lifecycle_report import process_costs
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);study=root/"study";baseline=root/"baseline"
            study.mkdir();baseline.mkdir()
            save(study/"process.json",{"seconds":3,"status":"passed"})
            save(baseline/"process.json",{"seconds":7,"status":"passed"})
            result=process_costs(study,additional_roots=[baseline,baseline,study])
            self.assertEqual(result["total_process_seconds"],10)
            self.assertEqual(result["receipt_count"],2)
            self.assertEqual(result["groups"]["baseline_preparation"]["process_seconds"],7)
