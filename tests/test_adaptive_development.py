import ast
import copy
import json
import unittest
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace

from agent import adaptive_policy as p
from agent.adaptive_scope import selected_worker


class AdaptiveContract(unittest.TestCase):
    def test_schema_consumer_roundtrip(self):
        value=dict(action='kernel',hypothesis='test',body='body',edits=[])
        self.assertEqual(p.consume(json.loads(json.dumps(value))),value)
        self.assertEqual(set(p.schema()['required']),set(value))
        for key in value:
            q=value.copy();q.pop(key)
            with self.assertRaises(ValueError):p.consume(q)

    def test_exact_source_and_graph_dedup_preserve_schedule(self):
        key=p.source_key('code',{'env':'e','inputs':'i'},'matmul_v1','L01',[512]*3)
        self.assertEqual(key,p.source_key('code',{'env':'e','inputs':'i'},'matmul_v1','L01',[512]*3))
        self.assertNotEqual(key,p.source_key('code',{'env':'new','inputs':'i'},'matmul_v1','L01',[512]*3))
        graph=dict(binaries=['b'],calls=[dict(grid=[1,1,1],block=[128,1,1],shared=0)],workspace=[])
        other=copy.deepcopy(graph);other['calls'][0]['block']=[256,1,1]
        self.assertNotEqual(p.graph_key(graph),p.graph_key(other))
        other=copy.deepcopy(graph);other['workspace']=[123]
        self.assertNotEqual(p.graph_key(graph),p.graph_key(other))

    def test_scope_is_hard_limit(self):
        with self.assertRaises(ValueError):p.require('matmul_v1','M03')
        with self.assertRaises(ValueError):p.require('matmul_v1','L01',[256]*3)

    def test_timing_filter_keeps_correctness_loop(self):
        source='''def run_request(request,rows):
    checked=[]
    for row in rows:
        checked.append(row['shape_id'])
    measured=[]
    for row in rows:
        measured.append(benchmark_weekly_pair(row))
    return checked,measured
'''
        tree=selected_worker(source);space=dict(benchmark_weekly_pair=lambda row:row['shape_id'])
        exec(compile(tree,'scope-test','exec'),space)
        checked,measured=space['run_request'](dict(timing_shape_id='L01'),[dict(shape_id='L01'),dict(shape_id='M03')])
        self.assertEqual(checked,['L01','M03']);self.assertEqual(measured,['L01'])

    def test_evidence_routing_and_no_duplicated_g0(self):
        base=dict(launch=dict(calls=[dict(grid=[32,32,1],block=[128,1,1],shared=1024)]),cu=80,
                  static_mmac=dict(status='absent'))
        q=p.payload('matmul_v1','L01',[512]*3,'full-source',dict(body='editable',mode='original'),'id',base,[])
        self.assertIn('MMAC is absent',q['route']);self.assertNotIn('g0',q)
        base['static_mmac']['status']='present'
        r=p.payload('matmul_v1','L01',[512]*3,'full-source',dict(body='editable',mode='original'),'id',base,[])
        self.assertNotEqual(q['route'],r['route'])
        self.assertIsNone(r['dynamic_metrics']['occupancy'])

    def test_stage_path_becomes_bound_receipt_before_handoff(self):
        # Exercise the real adapter boundary without importing a GPU toolchain on Windows.
        tree=ast.parse((Path(__file__).parents[1]/'agent/adaptive_development.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='measure')
        report={k:None for k in ('inputs','device','scoring_image','scorer_memory','task_hash',
                'timing_protocol_id','launch_binding','shape_set_sha256','tolerance_record')}
        report.update(plan={},status='provisional_pass',correctness=dict(cases=[dict(case_id='contract-other-shape')]))
        source=Path('report.json');proof=dict(path=str(source),sha256='verified')
        def receipt(path):
            self.assertIsInstance(path,Path)
            return proof
        scope=[]
        space=dict(stage=lambda *a:(source,report),receipt=receipt,
                   admitted=lambda *a:nullcontext(),device_slot=lambda **kw:nullcontext('slot'),
                   check_scope=lambda r,s:scope.append(s),package=lambda *a:('package','graphs'))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'adapter-test','exec'),space)
        t=SimpleNamespace(task='matmul_v1',target='L01',base=report,out=Path('.'),pci='pci',state=dict(candidates={}))
        ledger=SimpleNamespace(span=lambda *a,**kw:nullcontext())
        value=space['measure'](t,Path('.'),'G0','id',ledger)
        self.assertEqual(value,(proof,report,'graphs','package'))
        self.assertEqual(t.state['candidates']['id']['evaluation'],proof)
        self.assertEqual(scope,['L01'])


if __name__=='__main__':unittest.main()
