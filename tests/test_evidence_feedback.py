import unittest
from analysis.evidence_feedback import feedback,normalize_profile

class FeedbackBoundaryTests(unittest.TestCase):
    def sample(self):
        obs={"candidate_id":"x","compile":"passed","correctness":True,"latencies_us":{"1":12.,"128":15.},"qualified":True,"report_sha256":"report","oracle":1,"independent_confirmation":{"ratio":9},"T32":1,"FFN":2}
        raw={"traceEvents":[{"ph":"M","pid":2,"name":"process_name","args":{"name":"Compute on Device 7"}},{"ph":"X","pid":"2","name":"kernel","args":{"BeginNs":"1000","EndNs":"3000","args":"gridDimX=1, blockDimX=128"}}]}
        profile={"sha256":"rawhash","raw":raw,"acquisition":{"key":"once","seconds":2.}}
        return obs,profile
    def test_f0_cannot_see_latency_profile_or_hidden_results(self):
        obs,p=self.sample();v=feedback("F0",obs,p)
        self.assertEqual(v,{"candidate_id":"x","compile":"passed","correctness":True,"evidence_id":"report"})
    def test_f1_has_only_normal_timing_increment(self):
        obs,p=self.sample();a=feedback("F0",obs,p);b=feedback("F1",obs,p)
        self.assertEqual(set(b)-set(a),{"normal_timing"})
        self.assertNotIn("profile",b)
    def test_f2_f3_bind_same_raw_observation_and_acquisition(self):
        obs,p=self.sample();raw=feedback("F2",obs,p);structured=feedback("F3",obs,p)
        self.assertEqual(raw['profile']['source_sha256'],structured['profile']['source_sha256'])
        self.assertEqual(raw['profile']['acquisition'],structured['profile']['acquisition'])
        self.assertEqual(raw['profile']['raw'],p['raw'])
        self.assertEqual(structured['profile']['structured'],normalize_profile(p['raw']))
        self.assertEqual(structured['profile']['structured']['kernel_duration_sum_us'],2.)
        for mode in ['F0','F1','F2','F3']:
            self.assertFalse({'oracle','T32','FFN','independent_confirmation'}&feedback(mode,obs,p).keys())
    def test_unknown_mode_and_missing_profile_rejected(self):
        obs,p=self.sample()
        with self.assertRaises(ValueError):feedback('F4',obs,p)
        with self.assertRaises(ValueError):feedback('F3',obs,None)
