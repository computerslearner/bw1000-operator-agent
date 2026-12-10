import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from operator_bench.frozen_evaluate import load_binding, archived_inputs, accepted, evaluate


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        original = Path(__file__).resolve().parents[1]/'configs/tolerances_weekly_v2.json'
        self.registry = json.loads(original.read_text(encoding='utf-8'))
        self.registry['spec_snapshot']['path'] = 'spec.md'
        (self.root/'spec.md').write_text('test specification',encoding='utf-8')
        self.registry['spec_snapshot']['sha256'] = sha(self.root/'spec.md')
        (self.root/'reference.py').write_text('locked source',encoding='utf-8')
        self.owner = self.root/'observations'
        (self.owner/'cases').mkdir(parents=True)
        torch.save({'a':torch.tensor([1.,-1.]),'b':torch.tensor([-2.,2.])},self.owner/'cases/a.pt')
        self.record = {'task_id':'OP01','numeric_profile':'F32-v1','status':'measured_awaiting_joint_confirmation',
            'tolerance_status':'provisional','tolerance_record':{'atol':1e-6,'rtol':1e-6},
            'source_sha256':{'reference.py':sha(self.root/'reference.py')},
            'cases':[{'case_id':'test','artifact':'cases/a.pt','artifact_sha256':sha(self.owner/'cases/a.pt')}],
            'environment':{'torch':'test','cuda':'test','device':'test'}}
        self.registry['tasks'][0]['calibration_record'] = 'observations/record.json'
        self.refresh()

    def refresh(self):
        p=self.owner/'record.json';p.write_text(json.dumps(self.record),encoding='utf-8')
        self.registry['tasks'][0]['calibration_record_sha256']=sha(p)
        summary=self.root/'summary.json';summary.write_text('{}',encoding='utf-8')
        self.registry['calibration_summary']={'path':'summary.json','sha256':sha(summary)}
        (self.root/'configs').mkdir(exist_ok=True)
        self.path=self.root/'configs/tolerances_weekly_v2.json'
        self.path.write_text(json.dumps(self.registry),encoding='utf-8')

    def binding(self): return load_binding('OP01','add_relu',self.root)

    def test_frozen_registry_authorizes_new_validation_not_old_relabeling(self):
        binding=self.binding()
        self.assertEqual(binding['atol'],1e-6)
        self.assertEqual(binding['record']['tolerance_status'],'provisional')
        self.assertEqual(len(list(archived_inputs(binding))),1)

    def test_provisional_registry_is_rejected(self):
        self.registry['tolerance_status']='provisional';self.refresh()
        with self.assertRaises(ValueError):self.binding()

    def test_missing_joint_confirmation_is_rejected(self):
        self.registry['joint_confirmation']='pending';self.refresh()
        with self.assertRaises(ValueError):self.binding()

    def test_task_not_frozen_is_rejected(self):
        self.registry['tasks'][0]['tolerance_status']='provisional';self.refresh()
        with self.assertRaises(ValueError):self.binding()

    def test_task_freeze_version_must_match_registry(self):
        self.registry['tasks'][0]['frozen_version']='different-version';self.refresh()
        with self.assertRaises(ValueError):self.binding()

    def test_candidate_must_be_previously_calibrated(self):
        with self.assertRaises(ValueError):load_binding('OP01','unregistered',self.root)

    def test_threshold_mismatch_does_not_inherit_a_freeze(self):
        self.registry['tasks'][0]['atol']=1e-2;self.refresh()
        with self.assertRaises(ValueError):self.binding()

    def test_reference_source_change_invalidates_binding(self):
        (self.root/'reference.py').write_text('modified reference',encoding='utf-8')
        with self.assertRaises(ValueError):self.binding()

    def test_calibration_report_change_is_rejected(self):
        (self.owner/'record.json').write_text('{}',encoding='utf-8')
        with self.assertRaises(ValueError):self.binding()

    def test_archived_input_change_is_rejected(self):
        binding=self.binding()
        torch.save({'a':torch.ones(2),'b':torch.ones(2)},self.owner/'cases/a.pt')
        with self.assertRaises(ValueError):list(archived_inputs(binding))

    def test_checkpoint_path_must_stay_in_its_evidence_owner(self):
        self.record['cases'][0]['artifact']='../../outside.pt';self.refresh()
        with self.assertRaises(ValueError):list(archived_inputs(self.binding()))

    def test_wrong_input_dtype_rejected_even_with_matching_hash(self):
        torch.save({'a':torch.ones(2).half(),'b':torch.ones(2).half()},self.owner/'cases/a.pt')
        self.record['cases'][0]['artifact_sha256']=sha(self.owner/'cases/a.pt');self.refresh()
        with self.assertRaises(ValueError):list(archived_inputs(self.binding()))

    def test_only_a_new_successful_comparison_becomes_pass(self):
        self.assertEqual(accepted({'status':'provisional_pass'})['status'],'pass')
        for status in ('numeric_fail','interface_fail','reference_error','runtime_fail'):
            self.assertEqual(accepted({'status':status})['status'],status)

    def test_existing_observation_is_never_overwritten(self):
        path=self.root/'report.json';path.write_text('human result',encoding='utf-8')
        with self.assertRaises(FileExistsError):evaluate('OP01','add_relu',path,self.root)
        self.assertEqual(path.read_text(encoding='utf-8'),'human result')


if __name__=='__main__':unittest.main()
