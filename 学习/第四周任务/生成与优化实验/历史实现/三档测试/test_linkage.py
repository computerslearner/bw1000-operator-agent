"""CPU regressions for the learning adapter; no model requests or GPU kernels."""
import json
import tempfile
import unittest
from contextlib import nullcontext,contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import learning.pilot as module
import optimization.jobs as jobs
from harness.ledger import RunLedger
from runner.compare import learning_checked_call
from runner.task_registry import get_task_adapter


class LinkageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=module.LEARNING)
        self.addCleanup(self.temp.cleanup)
        self.p=module.Pilot.__new__(module.Pilot)
        self.p.work=Path(self.temp.name)
        self.p.evidence={}
        self.p.ledger=RunLedger()
        self.p.task='softmax_v1'
        self.p.adapter=get_task_adapter(self.p.task)
        self.p.shapes=('D07','D03','D04')

    def test_registered_source_and_json_slices_with_digest(self):
        p=self.p;source=p.work/'source.py';source.write_text('first\nsecond\nthird\n')
        p.register('source',source,'source')
        self.assertEqual(p.read_slice({'evidence_id':'source','start_line':2,'max_lines':1})['content'],'second')
        report=p.work/'report.json';report.write_text(json.dumps({'cases':[1,2],'other':3}))
        p.register('report',report,'report')
        self.assertNotIn('other',p.read_slice({'evidence_id':'report','json_key':'cases'})['content'])
        with self.assertRaises(ValueError):p.read_slice({'evidence_id':'arbitrary-file'})
        source.write_text('changed')
        with self.assertRaises(ValueError):p.read_slice({'evidence_id':'source'})

    def test_budget_rejection_precedes_registration(self):
        p=self.p;p.skill_read=True;p.records={str(i):{} for i in range(6)};p.store=Mock()
        with self.assertRaisesRegex(ValueError,'budget'):p.preflight({})
        p.store.load.assert_not_called()

    def test_failed_compile_is_charged_and_source_registered(self):
        p=self.p;folder=p.work/'bundle';(folder/'source').mkdir(parents=True)
        (folder/'source/generated.py').write_text('def build(): pass\n')
        candidate=SimpleNamespace(directory=folder,manifest={'entry':'generated.py'})
        p.records={'candidate':{}}
        with patch.object(module,'evaluate',side_effect=RuntimeError('forced compile failure')):
            result=p.capture('candidate',candidate,{'block':256,'threads':128})
        self.assertFalse(result['passed'])
        self.assertGreater(p.ledger.wall_costs_sec['evaluate_wall_sec'],0)
        self.assertIn('source:candidate',p.evidence)

    def test_profile_returns_analysis_and_cached_cost(self):
        p=self.p;folder=p.work/'profile';folder.mkdir()
        meta=folder/'metadata.json';meta.write_text('{}')
        analysis={'kernel_timing':{'median_us':3},'observed_launch_sequence':[{'grid':[7,1,1]}]}
        (folder/'analysis.json').write_text(json.dumps(analysis))
        report=p.work/'eval.json';report.write_text('{}')
        p.records={'candidate':{'passed':True,'report':str(report),'package':str(p.work/'device.json')}}
        p.launches=Mock(return_value={'D07':[{'block':[128,1,1]}]})
        with patch.object(module,'device_slot',return_value=nullcontext(9)), \
             patch.object(module,'score',return_value=(meta,{'status':'captured'})) as score, \
             patch.object(module,'analyze_profile',return_value=analysis):
            out=p.tool('collect_or_read_profile',{'candidate_id':'candidate','shape_id':'D07'})
            charged=p.ledger.wall_costs_sec['profile_wall_sec']
            p.profile('candidate','D07')
            score.assert_called_once()
        self.assertEqual(out['kernel_timing']['median_us'],3)
        self.assertEqual(out['observed_launch_sequence'][0]['grid'],[7,1,1])
        self.assertNotIn('metadata',out)
        self.assertGreater(charged,0)
        self.assertEqual(charged,p.ledger.wall_costs_sec['profile_wall_sec'])

    def test_existing_request_cannot_be_dispatched_again(self):
        p=self.p;(p.work/'model-01-request.json').write_text('{}')
        with patch.object(module,'_default_transport') as transport:
            with self.assertRaisesRegex(RuntimeError,'already dispatched'):
                module.admitted_reply({'base_url':'http://unused.invalid','timeout_seconds':1},[],p.ledger,1,p.work)
        if transport.return_value.called:self.fail('model transport was called')

    def test_softmax_independent_row_sum_check(self):
        task=SimpleNamespace(key='softmax_v1')
        for output,expected in [(torch.full((2,3),1/3,dtype=torch.float16),'provisional_pass'),
                                (torch.ones((2,3),dtype=torch.float16),'numeric_fail')]:
            with patch('runner.compare.check_observed_call',return_value={'status':'provisional_pass'}), \
                 patch('runner.weekly.make_timed_calls',return_value=(None,lambda:output)):
                result=learning_checked_call(task,None,{},(),{})
            self.assertEqual(result['status'],expected)
            self.assertIn('row_normalization',result)

    def test_model_mutex_never_takes_card_and_gpu_stage_releases_both(self):
        events=[]
        @contextmanager
        def fake_slot(path,**kwargs):
            events.append(('enter',str(path)))
            try:yield 9
            finally:events.append(('exit',str(path)))
        with patch.dict('os.environ',{'HLK_STAGE_CARD_LOCK':'1','HLK_DEVICE_PCI':'0000:86:00.0'}), \
             patch.object(jobs,'_file_slot',side_effect=fake_slot):
            with jobs.device_slot(self.p.work/'model.lock'):pass
            self.assertEqual(len(events),2)
            events.clear()
            with jobs.device_slot():pass
        card=str(jobs.LOCK.parent/'.card-0000_86_00.0.lock')
        self.assertEqual(events,[('enter',card),('enter',str(jobs.LOCK)),
                                 ('exit',str(jobs.LOCK)),('exit',card)])


if __name__=='__main__':unittest.main(verbosity=2)
