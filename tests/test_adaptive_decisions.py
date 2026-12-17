import ast
import copy
import hashlib
import json
import unittest
import os

from agent import adaptive_decisions as d
from agent import adaptive_policy as p
from tests.test_adaptive_offline_edits import RAW


HW=dict(wave=64,cu=80,lds_limit=65536,static_mmac=dict(status='present'))
SPECS=[('matmul_v1','L01',[512]*3),('layernorm_compat_v1','L03',[4096,1024]),('reduce_sum_v1','M03',[1024,256])]


class StructuredContract(unittest.TestCase):
    def test_only_joint_legal_options_reach_schema(self):
        for task,shape,dims in SPECS:
            options=d.options(task,shape,dims,HW)
            self.assertGreater(len(options),3)
            self.assertLessEqual(len(options),12)
            self.assertLess(len(json.dumps(options)),1800)
            self.assertEqual(d.schema(task,options)['properties']['choice']['enum'],list(options)+['stop'])
            for key,value in options.items():
                decision=d.wire_consume(task,json.loads(json.dumps(dict(choice=key,hypothesis='test'))),options)
                d.validate(task,shape,dims,decision,HW)
                if decision['strategy']=='row_cache':self.assertEqual(decision['parameters']['tile'],1024)
                if task=='reduce_sum_v1':self.assertGreaterEqual(decision['parameters']['threads'],64*decision['parameters']['rows'])
            first=next(iter(options));old=d.decision_key(dict(**options[first],hypothesis='test'))
            self.assertNotIn(old,[d.decision_key(v) for v in d.options(task,shape,dims,HW,[old]).values()])
        with self.assertRaises(ValueError):d.wire_consume('matmul_v1',dict(choice='injected',hypothesis='x'),{})

    def test_hardware_and_parameter_injection_rejected(self):
        p=dict(strategy='mmac_tiled',parameters=dict(bm=32,bn=32,bk=16,threads=128,stages=1),hypothesis='test')
        for field,value in [('threads',16),('bm',True),('bm','32;import os')]:
            q=copy.deepcopy(p);q['parameters'][field]=value
            with self.assertRaises(ValueError):d.validate('matmul_v1','L01',[512]*3,q,HW)
        for override in (dict(wave=32),dict(lds_limit=1),dict(static_mmac=dict(status='unknown'))):
            with self.assertRaises(ValueError):d.validate('matmul_v1','L01',[512]*3,p,{**HW,**override})
        with self.assertRaises(ValueError):d.validate('matmul_v1','M03',[512]*3,p,HW)

    def test_matrix_transform_preserves_parent_bridge_and_fallback(self):
        p=dict(strategy='mmac_tiled',parameters=dict(bm=32,bn=32,bk=16,threads=128,stages=1),hypothesis='historical')
        # Add a matrix operation to the inert fixture, never execute its DSL.
        raw=RAW.replace('T.clear(acc)',"shared = T.alloc_shared((block_m, block_k), 'float16')\n            T.clear(acc)\n            T.gemm(A, B, acc)")
        result=d.render(raw,'matmul_v1','L01',[512]*3,p,HW,hashlib.sha256(raw.encode()).hexdigest())
        tree=ast.parse(result['source']);parent=tree.body[0];original=ast.parse(raw).body[0]
        parent.name='build';self.assertEqual(ast.dump(parent),ast.dump(original))
        variant=tree.body[1];tiles={n.targets[0].id:n.value.value for n in variant.body if isinstance(n,ast.Assign)
              and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant)}
        self.assertEqual((tiles['block_m'],tiles['block_n'],tiles['block_k']),(32,32,16))
        self.assertEqual(result['source'].count('T.import_source('),2)
        self.assertIn('if dims == (512, 512, 512)',result['source'])

    def test_full_row_cache_and_grouped_parallel_have_coverage(self):
        cache=ast.parse(d._row_cache())
        self.assertIn("T.alloc_fragment((N,), 'float32')",ast.unparse(cache))
        self.assertEqual(ast.unparse(cache).count('X[row, col]'),1)
        self.assertIn('delta = x_row[col] - mean',ast.unparse(cache))
        grouped=ast.unparse(ast.parse(d._rows_parallel(4,128)))
        self.assertIn('T.Parallel(4, 128)',grouped);self.assertIn('dim=1',grouped)
        self.assertIn('out[row, 0] = red[r]',grouped)
        self.assertIn('T.serial(T.ceildiv(N, 128))',grouped)
        self.assertNotIn('T.serial(0, N)',grouped)

    def test_feedback_direction_and_fallback_are_explicit(self):
        row=dict(round=1,phase='timed',parent='g0',candidate='slow',decision={},
                 pair=dict(summary=dict(shapes=dict(L03=dict(speedup=.5,reference=dict(relative_iqr=.01),candidate=dict(relative_iqr=.01))))))
        value=d.feedback([row],'g0','g0')[0]
        self.assertEqual(value['faster'],'parent');self.assertEqual(value['candidate_time_change_percent'],100)
        self.assertTrue(value['parent_is_G0']);self.assertFalse(value['accepted_as_parent'])

    def test_configured_shape_registry_is_process_local(self):
        old=os.environ.get('HLK_ADAPTIVE_TARGETS')
        try:
            os.environ['HLK_ADAPTIVE_TARGETS']='{"layernorm_compat_v1":["L02",[2048,4096]]}'
            d.validate('layernorm_compat_v1','L02',[2048,4096],
                       dict(strategy='row_cache',parameters=dict(tile=4096,threads=64),hypothesis='x'),HW)
            with self.assertRaises(ValueError):d.validate('layernorm_compat_v1','L03',[4096,1024],
                       dict(strategy='row_cache',parameters=dict(tile=1024,threads=64),hypothesis='x'),HW)
        finally:
            if old is None:os.environ.pop('HLK_ADAPTIVE_TARGETS',None)
            else:os.environ['HLK_ADAPTIVE_TARGETS']=old

    def test_new_targets_accept_and_legacy_target_reject(self):
        old=os.environ.get('HLK_ADAPTIVE_TARGETS')
        try:
            os.environ['HLK_ADAPTIVE_TARGETS']='{"layernorm_compat_v1":["L02",[2048,4096]],"matmul_v1":["L02",[1024,1024,1024]],"reduce_sum_v1":["L01",[512,4096]]}'
            cases=[('layernorm_compat_v1','L02',[2048,4096],dict(strategy='row_cache',parameters=dict(tile=4096,threads=64))),
                   ('matmul_v1','L02',[1024,1024,1024],dict(strategy='mmac_tiled',parameters=dict(bm=16,bn=16,bk=16,threads=64,stages=1))),
                   ('reduce_sum_v1','L01',[512,4096],dict(strategy='rows_parallel',parameters=dict(rows=2,tile=256,threads=128)))]
            for task,shape,dims,value in cases:
                d.validate(task,shape,dims,{**value,'hypothesis':'x'},HW)
            with self.assertRaises(ValueError):d.require('layernorm_compat_v1','L03',[4096,1024])
        finally:
            if old is None:os.environ.pop('HLK_ADAPTIVE_TARGETS',None)
            else:os.environ['HLK_ADAPTIVE_TARGETS']=old

    def test_layernorm_campaign_request_schema_roundtrip(self):
        old=os.environ.get('HLK_ADAPTIVE_TARGETS');os.environ['HLK_ADAPTIVE_TARGETS']='{"layernorm_compat_v1":["L02",[2048,4096]]}'
        try:
            options=d.options('layernorm_compat_v1','L02',[2048,4096],HW)
            sent=d.schema('layernorm_compat_v1',options)
            self.assertEqual(set(sent['required']),{'choice','hypothesis'})
            choice=next(iter(options));value=d.wire_consume('layernorm_compat_v1',{'choice':choice,'hypothesis':'row cache hypothesis'},options)
            self.assertEqual(value['strategy'],options[choice]['strategy'])
            self.assertEqual(value['parameters'],options[choice]['parameters'])
        finally:
            if old is None:os.environ.pop('HLK_ADAPTIVE_TARGETS',None)
            else:os.environ['HLK_ADAPTIVE_TARGETS']=old

    def test_graph_schema_rejects_fingerprint_and_parameter_dict(self):
        graph=dict(binaries=['b'],calls=[dict(grid=[32,1,1],block=[64,1,1],shared=0)],workspace=[])
        key=p.graph_key(graph);self.assertEqual(len(key),64)
        with self.assertRaises(ValueError):p.graph_key(key)
        with self.assertRaises(ValueError):p.graph_key(dict(tile=4096,threads=64))


if __name__=='__main__':unittest.main()
