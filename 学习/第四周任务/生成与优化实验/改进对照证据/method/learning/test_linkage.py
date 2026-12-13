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
from learning.harness_improvements import (optimization_api,timing_contract,graph_identity,
                                         change_feedback,reject_placeholders)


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

    def test_completed_search_resumes_host_checks_without_model_dispatch(self):
        p=self.p;p.recover=True;p.arm='A';p.parent=p.best='baseline';p.submissions=[]
        p.records={'baseline':{'passed':True}};p.results=[{'label':'parent-pytorch'}]
        p.final_seeds=(1,2,3);p.profile=Mock();p.tool=Mock(return_value={})
        p.measure=Mock(side_effect=ValueError('host-check-reached'))
        module.save(p.work/'calibration.json',{'generated':{'threshold':.03}})
        module.save(p.work/'messages.json',[])
        module.save(p.work/'experiment.json',{})
        module.save(p.work/'search-completed.json',{'reason':'model stopped','best':'baseline'})
        with patch.object(module,'admitted_reply') as dispatch:
            with self.assertRaisesRegex(ValueError,'host-check-reached'):p.run()
            dispatch.assert_not_called()
        self.assertEqual(p.reason,'model stopped')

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

    def test_real_placeholder_is_rejected_but_validation_guards_are_allowed(self):
        from optimization.candidates import CandidateStore,task_contract_hash
        store=CandidateStore();task='softmax_v1'
        bad=store.load('e0ac67ccc9f1c33d87e99d8c24b7247dc28f3cd08b57bafb0553654692076968',
                       task_key=task,task_hash=task_contract_hash(task))
        with self.assertRaisesRegex(ValueError,'called placeholder tid_of'):reject_placeholders(bad.files)
        reject_placeholders({'good.py':b'def helper(x):\n if x < 0: raise ValueError("invalid")\n return x\ndef build(x): return helper(x)\n'})

    def test_actual_shape_change_is_reported_from_saved_device_packages(self):
        old=module.read(module.ROOT/'learning/three-scales/optimization/softmax_v1/candidates.json')
        parent=module.read(old['3b22ce54df99b3dfd144207214f4835b713d960c1755e01ffe704cda6fdcc659']['package'])
        child=module.read(old['a2c11eaff216af5e2855e7717a13ea5424b16643ddcaf2fbcb06644fc76be3e1']['package'])
        result=change_feedback(parent,child,{'D07':[7,1003],'D03':[128,1024],'D04':[512,4096]},
            ['D07','D03'],{'D04':{'block':[128,1,1]}})
        self.assertEqual(result['undeclared_changed_shapes'],['D04'])
        self.assertEqual(result['launch_prediction_mismatches'][0]['actual'],[[256,1,1]])

    def test_wrapper_only_saved_candidate_has_same_execution_identity(self):
        old=module.read(module.ROOT/'learning/three-scales/optimization/reduce_sum_v1/candidates.json')
        a=old['e825c87688355d9bf320f9dbd55f0b0aa78aebdde8deaab8ddc6bb731980073e']
        b=old['fd29cfb625a4965c003d9cb869ce76b71b97a0554e0d017c94d4999ae110bc11']
        contract=timing_contract('reduce_sum_v1',module.read(a['report']))
        self.assertFalse(contract['candidate_python_wrapper_timed'])
        self.assertEqual(graph_identity(module.read(a['package']),contract),graph_identity(module.read(b['package']),contract))
        changed={**contract,'launch_binding':{'backend':'different'}}
        self.assertNotEqual(graph_identity(module.read(a['package']),contract),graph_identity(module.read(a['package']),changed))

    def test_failed_preflight_consumes_submission_budget(self):
        p=self.p;p.arm='C';p.submissions=[];p.skill_read=False
        for i in range(5):
            with self.assertRaisesRegex(ValueError,'Read the frozen'):p.preflight({})
        with self.assertRaisesRegex(ValueError,'Five submission'):p.preflight({})
        self.assertEqual(len(module.read(p.work/'submissions.json')),5)

    def test_optimization_guidance_preserves_api_but_removes_generation_objective(self):
        text='Use T.Cast. this task values correctness and executable code, not speed.'
        revised=optimization_api(text)
        self.assertIn('T.Cast',revised);self.assertIn('paired full-call time',revised)
        self.assertNotIn('not speed',revised)

    def test_study_never_restarts_generation_or_dispatches_terminal_trials(self):
        import learning.run_three_scales as study
        work=self.p.work;module.save(work/'smoke-passed.json',{'passed':True})
        protocol={'search_order':[['reduce_sum_v1','A']],'generation_ids':{'reduce_sum_v1':'fixed-source-id'}}
        module.save(work/'protocol.json',protocol)
        with patch.object(study,'ROOT',work.parents[1]),patch.dict('os.environ',{'HLK_LEARNING_BATCH':'harness-improvement'}):
            # Redirect only this unit's batch path; verify the entry point rejects completed state.
            with patch.object(study,'read',side_effect=[protocol,{'status':'completed','tasks':{}}]), \
                 patch.object(Path,'open',return_value=nullcontext(Mock(fileno=lambda:9))), \
                 patch.object(Path,'exists',return_value=True),patch('fcntl.flock'), \
                 patch.object(study,'prepare') as generate,patch.object(study,'stage') as stage:
                with self.assertRaisesRegex(RuntimeError,'terminal'):study.improvement_study()
                generate.assert_not_called();stage.assert_not_called()
            with patch.object(study,'read',side_effect=[protocol,{'status':'running','tasks':{}}]), \
                 patch.object(Path,'open',return_value=nullcontext(Mock(fileno=lambda:9))), \
                 patch.object(Path,'exists',autospec=True,side_effect=lambda p:p.name!='decision.json'), \
                 patch('fcntl.flock'),patch.object(study,'save'), \
                 patch.object(study,'prepare') as generate,patch.object(study,'stage',return_value=0) as stage:
                study.improvement_study()
                generate.assert_not_called();stage.assert_called_once()
                self.assertIn('fixed-source-id',stage.call_args.args[1])


if __name__=='__main__':unittest.main(verbosity=2)
