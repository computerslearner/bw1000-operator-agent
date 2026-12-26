import unittest
from agent.matrix_diagnostic import roots
from agent.matrix_fringe import FRINGE
from agent.matrix_paths import DIRECT, MANUAL
from optimization.matrix_exploration import (feedback_view, next_parent, normalize_zero, partition, repair_hint,
                                             single_launch, structural)

DIMS = (257,1025,513)
CFG = (32,64,16,128)


def trial(parent="A",opponent="A",candidate="B",speed=.93):
    return dict(parent=parent,opponent=opponent,candidate=candidate,graph=candidate+"-graph",
                correct=True,structural=True,repair="change one operand",observation=2,
                stats=dict(iqr=.03,vs_base=speed,torch=1.2),proposal={"body":DIRECT})


class Explore(unittest.TestCase):
    def test_observed_regression(self):
        loop = FRINGE.replace("T.serial(steps)","T.Pipelined(steps,num_stages=2)")
        body = partition(DIMS,CFG,loop,loop)
        stats = dict(vs_base=.69633,iqr=.003)
        self.assertIn("T.copy",repair_hint(body,{"lds":0},stats,35.52/51.28))
        self.assertIsNone(repair_hint(body,{"lds":0},stats,None))
        self.assertIsNone(repair_hint(body,{"lds":0},stats,1.1))

    def test_cast_is_narrow(self):
        self.assertEqual(normalize_zero("T.cast(0,'float16')"),"T.Cast('float16', 0)")
        for value in ("T.cast(x,'float16')","T.cast(0,'float32')","T.cast(1,'float16')"):
            with self.assertRaises(ValueError):
                normalize_zero(value)

    def test_temporary_loss(self):
        first = trial()
        self.assertEqual(next_parent("A",[first],"feedback"),("B","A"))
        self.assertEqual(next_parent("A",[first],"greedy"),("A","A"))
        for speed,expected in ((.98,"A"),(1.07,"C")):
            second = trial("B","A","C",speed)
            self.assertEqual(next_parent("A",[first,second],"feedback"),(expected,expected))
        with self.assertRaisesRegex(ValueError,"parent"):
            next_parent("A",[first,trial()],"feedback")

    def test_guard(self):
        for flag in ({"correct":False},{"repair":None},{"stats":None},{"structural":False},
                     {"stats":dict(iqr=.2,vs_base=2)}):
            self.assertEqual(next_parent("A",[trial()|flag],"feedback"),("A","A"))
        second = trial("B","A","C",1.3)|{"graph":"B-graph"}
        self.assertEqual(next_parent("A",[trial(),second],"feedback"),("A","A"))

    def test_blind(self):
        slow = [trial()]
        fast = [trial(speed=1.2)]
        self.assertEqual(feedback_view(slow,"blind"),feedback_view(fast,"blind"))
        self.assertEqual(next_parent("A",slow,"blind")[0],next_parent("A",fast,"blind")[0])
        self.assertNotEqual(feedback_view(slow,"feedback"),feedback_view(fast,"feedback"))
        self.assertEqual(set(feedback_view(fast,"blind")[0]),{"proposal"})

    def test_fringe(self):
        body = partition(DIMS,CFG,DIRECT,FRINGE)
        self.assertTrue(structural(body,DIRECT,CFG))
        self.assertTrue(structural(DIRECT,MANUAL,CFG))
        self.assertFalse(structural(DIRECT,DIRECT.replace("ko","index"),CFG))
        for bad in (FRINGE.replace("steps","steps-1"),FRINGE+"\n"+FRINGE):
            with self.assertRaises(ValueError):
                partition(DIMS,CFG,DIRECT,bad)
        for bad in ((258,1025,513),(257,1025,514),(257,1026,513)):
            with self.assertRaises(ValueError):
                partition(bad,CFG,DIRECT,FRINGE)

    def test_graph(self):
        call = dict(grid=[17,9,1],block=[128,1,1],shared=0)
        graph = dict(calls=[call],workspace=[])
        single_launch(graph,DIMS,CFG)
        for bad in (dict(calls=[call,call]),dict(workspace=[4]),
                    dict(calls=[call|dict(grid=[16,9,1])])):
            with self.assertRaises(ValueError):
                single_launch(graph|bad,DIMS,CFG)

    def test_errors(self):
        r = roots("error: constexpr\nerror: __builtin_hcu_matrix_load_a\nerror: __builtin_hcu_ds_read_b")
        self.assertTrue(r["constexpr"] and r["matrix_load"] and r["ds_read"])
