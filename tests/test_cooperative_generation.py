"""Exercise the trusted controller function with an inert generation state machine."""
import ast
import contextlib
import types
import unittest
from pathlib import Path


class GeneratedRequests(unittest.TestCase):
    def check_state(self,status):
        source=Path(__file__).resolve().parents[1]/'agent/cooperative_study.py'
        fn=next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                if isinstance(n,ast.FunctionDef) and n.name=='generate')
        state=dict(status=status,model_calls=1,config={},task='test');calls=[]
        class Existing:
            def __truediv__(self,other):return self
            def exists(self):return True
        def resume(*a,**kw):
            calls.append('resume');state['status']='failed' if state['model_calls']==1 else 'provisional_pass'
        def repair(*a,**kw):
            calls.append('repair');state.update(model_calls=2,status='awaiting_device')
        config=Path('/config')
        namespace=dict(generation=types.SimpleNamespace(RUNS=Existing(),resume=resume,repair=repair),
            read=lambda p:state.copy(),bound=lambda ref:config,REPAIR={'failed'},
            admitted=lambda *a:contextlib.nullcontext(),service=lambda *a:contextlib.nullcontext(),
            verify_assigned_device=lambda:dict(pci_bus_id='pci'))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),namespace)
        result=namespace['generate'](Path('.'),'test','id',config,
                   types.SimpleNamespace(span=lambda *a,**k:contextlib.nullcontext()))
        return calls,result

    def test_device_failure_uses_only_registered_second_request(self):
        calls,r=self.check_state('awaiting_device')
        self.assertEqual(calls,['resume','repair','resume'])
        self.assertEqual((r['status'],r['model_calls']),('provisional_pass',2))

    def test_unknown_running_request_never_redispatched(self):
        calls,r=self.check_state('running')
        self.assertEqual(calls,[])
        self.assertEqual(r['model_calls'],1)


if __name__=='__main__':unittest.main()
