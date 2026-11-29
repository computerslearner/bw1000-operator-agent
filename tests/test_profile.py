import unittest

from runner.profile import validate_selection, trace_calls, analyze_trace, parse_launch_arguments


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

    def test_r07_selection_uses_the_long_row_shape_and_rejects_mismatched_dimensions(self):
        baseline=self.baseline()
        baseline['inputs']['cases']['R07-uniform-s2026']={'M':4,'N':16384,'seed':2026}
        selected=validate_selection(baseline,'R07','candidate',20)
        self.assertEqual((selected['M'],selected['N']),(4,16384))
        baseline['inputs']['cases']['R07-uniform-s2026']['N']=4097
        with self.assertRaises(ValueError):validate_selection(baseline,'R07','candidate',20)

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


class ProfileAnalysisTests(unittest.TestCase):
    def metadata(self):
        return {"status":"captured","repeats":2,"command":["hipprof","--trace-off"],
                "implementation":"candidate","range_label":"test",
                "worker":{"diagnostic_window":{"calls":2},"trace_control":"roctracer_start/stop"}}

    def document(self):
        base=2**60+123
        arguments="hipModuleLaunchKernel(gridDimX=1, gridDimY=1, gridDimZ=1, blockDimX=128, blockDimY=1, blockDimZ=1, sharedMemBytes=512)"
        def event(name,pid,start,end,**extra):
            return {"ph":"X","name":name,"pid":str(pid),"ts":"0","dur":"999999",
                    "args":{"BeginNs":str(base+start),"EndNs":str(base+end),
                            "DurationNs":str(end-start),**extra}}
        return {"traceEvents":[
            {"ph":"M","pid":0,"name":"process_name","args":{"name":"[1] Runtime API"}},
            {"ph":"M","pid":1,"name":"process_name","args":{"name":"[3] Compute on Device 1"}},
            event("hipModuleLaunchKernel",0,10,500,api_type="hip"),
            event("main_kernel",1,1000,5000,args=arguments),
            event("hipModuleLaunchKernel",0,6000,6500,api_type="hip"),
            event("main_kernel",1,7000,13000,args=arguments),
            event("hipDeviceSynchronize",0,12000,15000,api_type="hip")]}

    def test_ns_fields_override_rounded_chrome_times_and_preserve_scope_counts(self):
        result=analyze_trace(self.document(),self.metadata())
        self.assertEqual(result["kernel_calls"],2)
        self.assertEqual(result["kernel_timing"]["median_us"],5)
        self.assertEqual(result["kernel_sum_us"],10)
        self.assertEqual(result["kernel_active_union_us"],10)
        self.assertEqual(result["kernel_span_us"],12)
        self.assertEqual(result["inter_kernel_gap_us"],2)
        self.assertEqual(result["launch_configurations"][0]["grid_blocks"],[1,1,1])
        self.assertEqual(result["launch_configurations"][0]["block_threads"],[128,1,1])
        self.assertFalse(result["named_range_observed"])
        self.assertIsNone(result["hardware_counters"]["memory_bandwidth"])

    def test_both_hip_launch_argument_formats_and_missing_fields_are_distinguished(self):
        parsed=parse_launch_arguments("hipLaunchKernel(numBlocks={z=1, y=1, x=128}, dimBlocks={z=1, y=1, x=512}, sharedMemBytes=2048)")
        self.assertEqual(parsed["grid_blocks"],[128,1,1])
        self.assertEqual(parsed["threads_per_block"],512)
        self.assertEqual(parsed["dynamic_shared_bytes"],2048)
        missing=parse_launch_arguments("")
        self.assertIsNone(missing["grid_blocks"])
        self.assertIsNone(missing["dynamic_shared_bytes"])

    def test_empty_or_unscoped_trace_cannot_be_reported_as_zero_cost(self):
        with self.assertRaises(ValueError):analyze_trace({"traceEvents":[]},self.metadata())
        wrong=self.metadata();wrong["command"]=["hipprof"]
        with self.assertRaises(ValueError):analyze_trace(self.document(),wrong)
        wrong=self.metadata();wrong["worker"]["diagnostic_window"]["calls"]=3
        with self.assertRaises(ValueError):analyze_trace(self.document(),wrong)


if __name__ == "__main__":
    unittest.main()


class ProfileCounterCommandTests(unittest.TestCase):
    def test_pmc_is_explicit_and_does_not_change_activity_default(self):
        from pathlib import Path
        from runner.profile import profile_command
        activity=profile_command(Path("/capture"),Path("/request.json"),False)
        pmc=profile_command(Path("/capture"),Path("/request.json"),True)
        self.assertNotIn("--pmc",activity)
        self.assertIn("--pmc",pmc)
        self.assertEqual([x for x in pmc if x!="--pmc"],activity)
        with self.assertRaises(ValueError):profile_command(Path("/capture"),Path("/request.json"),"yes")
