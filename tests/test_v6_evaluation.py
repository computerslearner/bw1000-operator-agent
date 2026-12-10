import importlib.util
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'results/engineering/operator_skills/v6_evaluation01'
sys.path.insert(0,str(SCRIPTS))
import worker


class EvaluationPolicyTests(unittest.TestCase):
    def items(self):
        return [dict(index=i,plan={'strategy':'a' if i<3 else 'b'},vector=[1.,i+1.,0.,0.,0.,0.]) for i in range(6)]

    def test_failed_complete_set_has_no_score(self):
        self.assertIsNone(worker.geometric([1.2,None,1.6]))

    def test_score_is_geometric_not_arithmetic(self):
        self.assertAlmostEqual(worker.geometric([.5,2.]),1.)

    def test_random_does_not_repeat_or_see_future_results(self):
        items=self.items();history=[]
        for _ in items:
            item=worker.choose(items,history,'random',17)
            self.assertNotIn(item['index'],[h['index'] for h in history])
            history.append({'index':item['index'],'status':'failed'})
        self.assertIsNone(worker.choose(items,history,'random',17))

    def test_independent_seeds_change_random_order(self):
        items=self.items()
        orders=[]
        for seed in [81017,81029,81043]:
            history=[]
            for _ in items:
                item=worker.choose(items,history,'random',seed)
                history.append({'index':item['index']})
            orders.append(tuple(h['index'] for h in history))
        self.assertEqual(len(set(orders)),3)

    def test_structural_covers_structures_then_uses_observations(self):
        items=self.items();history=[dict(index=0,wall_geomean_us=10.)]
        self.assertEqual(worker.choose(items,history,'structural',17)['plan']['strategy'],'b')
        history.append(dict(index=3,wall_geomean_us=2.))
        self.assertEqual(worker.choose(items,history,'structural',17)['plan']['strategy'],'b')

    def test_failures_are_visited_but_not_regression_targets(self):
        items=self.items();history=[dict(index=0,status='correctness_failed')]
        selected=worker.choose(items,history,'calibrated',17)
        self.assertNotEqual(selected['index'],0)


if __name__=='__main__':unittest.main()
