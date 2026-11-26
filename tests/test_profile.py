import unittest

from runner.profile import validate_selection, trace_calls


class ProfileCaptureTests(unittest.TestCase):
    def baseline(self):
        return {"task_id":"OP02","numeric_profile":"F32-v1","spec_version":"weekly-v2.0",
                "status":"provisional_pass","correctness":{"status":"provisional_pass"},
                "inputs":{"cases":{"R05-uniform-s2026":{"M":1,"N":4097,"seed":2026}}}}

    def test_selection_uses_approved_baseline_case_and_rejects_failed_or_wrong_task(self):
        case=validate_selection(self.baseline(),"R05","candidate",20)
        self.assertEqual((case["M"],case["N"],case["seed"]),(1,4097,2026))
        for key,value in (("task_id","OP01"),("status","numeric_fail")):
            baseline=self.baseline();baseline[key]=value
            with self.assertRaises(ValueError):validate_selection(baseline,"R05","candidate",20)
        for repeats in (0,True,101):
            with self.assertRaises(ValueError):validate_selection(self.baseline(),"R05","candidate",repeats)

    def test_trace_region_has_exact_call_count_and_synchronizes_before_stop(self):
        events=[]
        class Control:
            def start(self,label):events.append("start:"+label)
            def stop(self):events.append("stop")
        ticks=iter([0,4000])
        result=trace_calls(lambda:events.append("call"),3,Control(),"scope",
                           synchronize=lambda:events.append("sync"),clock_ns=lambda:next(ticks))
        self.assertEqual(events,["sync","start:scope","call","call","call","sync","stop"])
        self.assertEqual(result["calls"],3)
        self.assertEqual(result["instrumented_wall_us"],4)
        self.assertFalse(result["normal_benchmark"])

    def test_trace_is_stopped_even_when_the_target_raises(self):
        events=[]
        class Control:
            def start(self,label):events.append("start")
            def stop(self):events.append("stop")
        def fail():raise RuntimeError("controlled error")
        with self.assertRaises(RuntimeError):
            trace_calls(fail,3,Control(),"scope",synchronize=lambda:None)
        self.assertEqual(events,["start","stop"])


if __name__ == "__main__":
    unittest.main()
