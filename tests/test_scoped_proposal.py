import unittest
from agent.scoped_proposal import prepare
from optimization.exploration_policy import Program,view
from optimization.matrix_exploration import partition
from agent.matrix_paths import DIRECT
from agent.matrix_fringe import FRINGE


class Scoped(unittest.TestCase):
    def test_roles(self):
        dims=[257,1025,513]
        cfg=(32,64,16,128)
        parent=Program(partition(dims,cfg,DIRECT,FRINGE),cfg)
        for arm in ("feedback","blind"):
            history=[]
            for n in (1,2,3):
                payload=view("tail",dims,parent,history,arm,{parent.identity})
                packet,system,schema=prepare("tail",payload,parent)
                if n==1:
                    self.assertNotIn("launch",schema["properties"])
                    self.assertIn("body",schema["properties"])
                    self.assertNotIn("else:",packet["editable"])
                else:
                    self.assertNotIn("body",schema["properties"])
                    self.assertEqual(set(schema["properties"]["launch"]["enum"]),{"TILE","BK"})
                history.append(dict(phase="timed",stats=dict(torch=1.2,vs_base=.95)))

    def test_repair(self):
        p=Program(DIRECT,(64,64,64,256))
        payload=view("aligned",[512,512,512],p,[dict(phase="compile",error="failure")],
                     "feedback",{p.identity})
        self.assertIn("body",prepare("aligned",payload,p)[2]["properties"])

    def test_profile_repair_can_rewrite_operands(self):
        dims=[257,1025,513]
        cfg=(32,64,16,128)
        p=Program(partition(dims,cfg,DIRECT,FRINGE),cfg)
        history=[dict(phase="timed",stats=dict(torch=1.1,vs_base=.75))]
        for arm in ("blind","feedback"):
            payload=view("tail",dims,p,history,arm,{p.identity},"repair LDS")
            packet,_,schema=prepare("tail",payload,p)
            self.assertEqual("body" in schema["properties"],arm=="feedback")
            self.assertEqual("repair" in packet,arm=="feedback")
            self.assertEqual("last_trial" in packet,arm=="feedback")
