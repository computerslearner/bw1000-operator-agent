import ast
import hashlib
import unittest
from types import SimpleNamespace

from agent import adaptive_offline_edits as e


RAW = '''def build(*dims, block=256, threads=128):
    M, N, K = dims
    block_m = 16
    block_n = 16
    block_k = 16
    @T.prim_func
    def op(A, B, C):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), threads=threads) as (bx, by):
            T.import_source(BRIDGE_LITERAL)
            acc = T.alloc_fragment((block_m, block_n), 'float32')
            T.clear(acc)
    return block_m, block_n, block_k
'''.replace('BRIDGE_LITERAL', repr(e.BRIDGE))


class OfflineEditContract(unittest.TestCase):
    def apply(self, old, new, raw=RAW, **kw):
        args=dict(task='matmul_v1', shape='L01', dims=[512]*3,
                  proposal=dict(action='schedule', edits=[dict(old=old,new=new)]),
                  verified_parent_sha256=hashlib.sha256(raw.encode()).hexdigest())
        args.update(kw)
        return e.replay(raw, **args)

    def test_host_edit_and_target_only_dispatch(self):
        r=self.apply('block_m = 16\nblock_n = 16','block_m = 32\nblock_n = 32')
        self.assertFalse(r['compiled']);self.assertFalse(r['performance_claim'])
        self.assertNotIn('block_m = 16',r['context']['editable_body'])
        space=dict(T=SimpleNamespace(prim_func=lambda f:f))
        exec(compile(r['source'],'offline-fixture','exec'),space)
        self.assertEqual(space['build'](512,512,512),(32,32,16))
        self.assertEqual(space['build'](256,512,512),(16,16,16))
        original=ast.parse(RAW).body[0];fallback=ast.parse(r['source']).body[0]
        fallback.name='build'
        self.assertEqual(ast.dump(original),ast.dump(fallback))

    def test_wave64_rejects_second_real_mechanism(self):
        with self.assertRaisesRegex(ValueError,'Wave64'):
            self.apply('threads=threads','threads=16')
        self.apply('threads=threads','threads=64')

    def test_host_injection_and_precision_rejected(self):
        for new in ('block_m = 32\nimport os','block_m = f()', 'block_m = 32.0',
                    'block_m = True','block_m = 16 * 2','other = 32', 'block_m = 0'):
            with self.subTest(new=new),self.assertRaises(ValueError):
                self.apply('block_m = 16',new)
        with self.assertRaises(ValueError):self.apply("'float32'","'float16'")

    def test_no_added_or_changed_bridge(self):
        ctx=e.context(RAW,'matmul_v1','L01',[512]*3,hashlib.sha256(RAW.encode()).hexdigest())
        body=ctx['editable_body']
        for proposed in (body.replace(e.BRIDGE.strip(),'bad source'),
                         body+'\nT.import_source('+repr(e.BRIDGE)+')',
                         body.replace('T.import_source('+repr(e.BRIDGE)+')','T.clear(acc)')):
            with self.subTest(proposed=proposed),self.assertRaises(ValueError):
                e._validate_kernel(body,proposed,dict(threads=128))
        no_bridge=body.replace('    T.import_source('+repr(e.BRIDGE)+')\n','')
        with self.assertRaisesRegex(ValueError,'verbatim'):
            e._validate_kernel(no_bridge,body,dict(threads=128))

    def test_scope_and_parent_proof_required(self):
        for override in (dict(shape='M03'),dict(dims=[256]*3),dict(verified_parent_sha256='wrong')):
            with self.subTest(override=override),self.assertRaises(ValueError):
                self.apply('block_m = 16','block_m = 32',**override)


if __name__=='__main__':unittest.main()
