import ast
import copy
import hashlib
import json
import unittest

from agent import adaptive_decisions as d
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


if __name__=='__main__':unittest.main()
