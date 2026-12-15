import unittest
from analysis.holdout import score


class Transfer(unittest.TestCase):
    def test_strict_threshold_and_integrity(self):
        def row(speed):
            def wall(v):
                return dict(wall_group_mean_us=dict(samples_us=[v]*15))
            return dict(checks=["provisional_pass"]*3,hashes=[[],[],[]],
                        timing=dict(reference=wall(speed),candidate=wall(1),wall_speedup=speed))
        self.assertTrue(score([row(2)]*3)["passed"])
        self.assertFalse(score([row(2),row(1.5),row(2)])["passed"])
        with self.assertRaises(ValueError):
            score([row(2)])
        bad=row(2)
        bad["timing"]["wall_speedup"]=3
        with self.assertRaises(ValueError):
            score([bad]*3)
        bad["checks"][0]="failed"
        bad["timing"]=None
        self.assertFalse(score([bad,row(2),row(2)])["correct"])
