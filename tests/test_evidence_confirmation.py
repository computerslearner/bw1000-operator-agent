import unittest
from optimization.evidence_confirmation import assess, agreed


def observation():
    return {"correctness":True,"qualified":True,"shapes":[
        {"qualified":True,"windows":[{"gate":{"passed":True,"minimum_gain":.03}}],
         "timing":{"stable":True,"speedup":1.05}} for _ in range(2)]}


class ConfirmationGateTests(unittest.TestCase):
 def test_requires_both_shapes_and_two_independent_confirmations(self):
    a=assess(observation())
    assert a["passed"] and not agreed([a]) and agreed([a,a])
    b=observation();b["shapes"][0]["qualified"]=False
    assert not assess(b)["passed"]


 def test_uses_noise_threshold_and_worst_regression(self):
    a=observation();a["shapes"][0]["windows"][-1]["gate"]["minimum_gain"]=.12
    assert not assess(a)["passed"]
    b=observation();b["shapes"][0]["timing"]["speedup"]=.89;b["shapes"][1]["timing"]["speedup"]=2
    assert not assess(b)["passed"]


 def test_diagnostic_or_missing_shape_cannot_promote(self):
    a=observation();a["correctness"]=False
    assert not assess(a)["passed"]
    assert not assess({"shapes":[]})["passed"]
