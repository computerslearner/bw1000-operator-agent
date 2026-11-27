import copy
import unittest

from runner.compare import validate_pair


class ConfigurationComparisonTests(unittest.TestCase):
    def pair(self):
        baseline = {
            "task_id": "OP02", "numeric_profile": "F32-v1", "spec_version": "weekly-v2.0",
            "status": "provisional_pass", "scope_selection": "all",
            "compile": {"status": "passed"}, "source_hash": "source", "task_hash": "task",
            "environment_id": "environment", "device": {"pci_bus_id": "card1"},
            "tolerance_record": {"state": "provisional", "atol": 1e-3, "rtol": 1e-5},
            "plan": {"block": 256, "threads": 128},
            "correctness": {"status": "provisional_pass", "cases": [
                {"case_id": str(i), "status": "provisional_pass"} for i in range(20)]},
            "coverage": [{"shape_id": f"R{i:02}", "correctness_status": "provisional_pass"}
                         for i in range(1, 9)],
            "inputs": {"cases": {"case": {"seed": 2026, "input_sha256": "values", "file_sha256": "file"}}}}
        candidate = copy.deepcopy(baseline)
        candidate["plan"]["threads"] = 256
        return baseline, candidate

    def test_shape_selection_keeps_only_r07_seed2026_and_preserves_default_all(self):
        from runner.compare import select_timing_rows
        records={f'R{i:02}':{'shape_id':f'R{i:02}','M':4,'N':16384,'seed':2026,'pattern':'uniform'} for i in range(1,9)}
        records['other_seed']={**records['R07'],'seed':2027}
        records['special']={**records['R07'],'pattern':'ones'}
        self.assertEqual(len(select_timing_rows(records)),8)
        self.assertEqual(select_timing_rows(records,'R07'),[records['R07']])
        with self.assertRaises(ValueError):select_timing_rows(records,'R09')

    def loading_pair(self):
        from runner.contract import ROOT
        baseline,candidate=self.pair()
        baseline['plan']['threads']=256
        baseline['source_path']=str(ROOT/'kernels/hcu/reduce_sum_fp32.py')
        candidate['source_path']=str(ROOT/'kernels/hcu/reduce_sum_fp32_buffer.py')
        candidate['source_hash']='buffer-source'
        return baseline,candidate

    def test_registered_scalar_buffer_pair_keeps_the_same_256_thread_plan(self):
        validate_pair(*self.loading_pair(),experiment='scalar-buffer')
        with self.assertRaises(ValueError):validate_pair(*self.loading_pair())

    def test_loading_pair_rejects_unregistered_sources_or_other_plan_changes(self):
        for change in ('threads','source','input'):
            baseline,candidate=self.loading_pair()
            if change=='threads':candidate['plan']['threads']=128
            if change=='source':candidate['source_path']='/tmp/unregistered.py'
            if change=='input':candidate['inputs']['cases']['case']['input_sha256']='other'
            with self.assertRaises(ValueError):validate_pair(baseline,candidate,experiment='scalar-buffer')

    def test_same_saved_values_and_only_thread_count_change_are_accepted(self):
        validate_pair(*self.pair())

    def test_agent_registry_accepts_direct_default_buffer_and_self_control_only_when_registered(self):
        from types import SimpleNamespace
        from runner.contract import ROOT
        baseline, candidate = self.loading_pair()
        baseline['plan']['threads'] = 128
        registry = SimpleNamespace(root=ROOT, candidates={str(i): {
            'source': str(__import__('pathlib').Path(r['source_path']).relative_to(ROOT)),
            'source_sha256': r['source_hash'], 'plan': r['plan']} for i, r in enumerate((baseline,candidate))})
        validate_pair(baseline, candidate, experiment='agent-registry', registry=registry)
        validate_pair(baseline, baseline, experiment='agent-registry', registry=registry)
        candidate['source_hash'] = 'unregistered'
        with self.assertRaises(ValueError):
            validate_pair(baseline, candidate, experiment='agent-registry', registry=registry)

    def test_different_source_contract_environment_or_device_is_rejected(self):
        for key in ("source_hash", "task_hash", "environment_id", "task_id"):
            baseline, candidate = self.pair()
            candidate[key] = "different"
            with self.assertRaises(ValueError):
                validate_pair(baseline, candidate)
        baseline, candidate = self.pair()
        candidate["device"]["pci_bus_id"] = "card2"
        with self.assertRaises(ValueError):
            validate_pair(baseline, candidate)

    def test_same_seed_with_changed_values_or_file_is_rejected(self):
        for key in ("input_sha256", "file_sha256"):
            baseline, candidate = self.pair()
            candidate["inputs"]["cases"]["case"][key] = "changed"
            with self.assertRaises(ValueError):
                validate_pair(baseline, candidate)

    def test_one_failed_case_cannot_hide_behind_a_passed_summary(self):
        baseline, candidate = self.pair()
        candidate["correctness"]["cases"][-1]["status"] = "numeric_fail"
        with self.assertRaises(ValueError):
            validate_pair(baseline, candidate)

    def test_partial_coverage_or_an_additional_parameter_change_is_rejected(self):
        baseline, candidate = self.pair()
        candidate["coverage"].pop()
        with self.assertRaises(ValueError):
            validate_pair(baseline, candidate)
        baseline, candidate = self.pair()
        candidate["plan"]["block"] = 512
        with self.assertRaises(ValueError):
            validate_pair(baseline, candidate)


if __name__ == "__main__":
    unittest.main()
