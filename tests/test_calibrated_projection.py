import unittest
from pathlib import Path
from agent import generation_joint_projection as joint
from agent import generation_projection_widths as widths
from agent.generation_evidence import read,ref
from runner.contract import ROOT

class CalibratedProjectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg=read(ROOT/"configs/source_generation_calibrated_projection.json")
        self.binding=self.cfg["projection_calibration"]
        self.raw=read(self.binding["path"])

    def test_calibration_is_separate_from_verification(self):
        payload={"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}}
        strategy=self.cfg["model"]["generation_first_draft"]
        actual=joint.first_draft_context(payload,strategy)
        self.assertEqual(actual["public_projection"]["measured_dispatch"]["ordered_observed_ranges"],self.raw["ordered_observed_ranges"])
        self.assertNotIn("sources",actual["public_projection"]["measured_dispatch"])
        self.assertNotIn("measured_dispatch",payload["public_projection"])
        with self.assertRaises(ValueError):
            joint.calibration_context(dict(self.binding,sha256="0"*64))
        self.assertNotIn("measured_dispatch",joint.first_draft_context(payload,{k:v for k,v in strategy.items() if k!="calibration"})["public_projection"])

    def test_expanded_suite_preserves_all_older_inputs(self):
        old=widths.inputs(ref(widths.SPEC),joint.worker.TASK)
        new=widths.inputs(self.cfg["projection_width_validation"],joint.worker.TASK)
        self.assertEqual(new["cases"][:len(old["cases"])],old["cases"])
        self.assertEqual(new["tolerance"],old["tolerance"])
        self.assertEqual(len({tuple(row["shape"]) for row in new["cases"]}),10)
        self.assertEqual(len({row["input_sha256"] for row in new["cases"]}),10)
        with self.assertRaises(ValueError):
            widths.inputs(self.binding,joint.worker.TASK)

    def test_section_transport_reconstructs_and_verifies_both_reductions(self):
        import hashlib,json
        from agent.projection_source_sections import FIELDS,decode
        values=("def build(M,N,K,block=256,threads=128):","    groups = 4","    acc = 0",
                "    if groups == 1:\n        for i in range(K): acc += i",
                "    else:\n        for g in range(groups): acc += g","    out = acc","    return out")
        parts=dict(zip(FIELDS,values))
        body,receipt=decode(json.dumps(parts))
        self.assertEqual(body,"\n".join(values))
        self.assertEqual(receipt["source_sha256"],hashlib.sha256(body.encode()).hexdigest())
        self.assertEqual(receipt["source_bytes_added"],len(values)-1)
        with self.assertRaises(ValueError):
            decode(json.dumps(dict(parts,long_k="    else:\n        pass")))
        with self.assertRaises(ValueError):
            decode(json.dumps(parts)[:-1]+', "short_k":"pass"}')

    def test_section_repair_sees_the_previous_body_and_the_frozen_call(self):
        import json
        from tempfile import TemporaryDirectory
        from agent.generation_contract import ContractSourceAdvisor
        from agent.generation_feedback import add_feedback
        from agent.projection_source_sections import FIELDS, decode

        cfg = ROOT / "configs/source_generation_projection_sections.json"
        model = read(cfg)["model"]
        parts = dict(zip(FIELDS, ("def build(M,N,K):", "    groups = 4", "    acc = 0",
            "    if groups == 1:\n        for i in range(K): acc += i",
            "    else:\n        for g in range(groups): acc += g", "    out = acc", "    return out")))
        raw = json.dumps(parts)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            state = {"stage":"register", "error":"build must accept block and threads", "config":ref(cfg)}
            for finish in ("stop", "length"):
                choice = {"finish_reason":finish, "message":{"content":raw}}
                (root / "response.json").write_text(json.dumps({"choices":[choice]}))
                feedback = add_feedback({"prior_files":{}}, state, root)
                expected = {"generated.py":decode(raw)[0]} if finish == "stop" else {}
                self.assertEqual(feedback["prior_files"], expected)
        request = ContractSourceAdvisor(model).request_data({"task":{"task_key":joint.worker.TASK},
            "public_projection":{"shapes":[]}, "previous_result":{"instruction":"Return Python.", "error":state["error"]}})
        payload = json.loads(request["messages"][-1]["content"])
        self.assertIn("sections", payload["previous_result"]["instruction"])
        self.assertEqual(payload["previous_result"]["error"],state["error"])
        self.assertEqual(payload["public_projection"]["measured_dispatch"], joint.calibration_context(self.binding))

    def test_full_module_repair_keeps_all_public_projection_evidence(self):
        import json
        from agent.generation_contract import ContractSourceAdvisor
        model = self.cfg["model"]
        bare = {"task":{"task_key":joint.worker.TASK}, "public_projection":{"shapes":[[6,3072,18432]]}}
        advisor = ContractSourceAdvisor(model)
        def sent(payload):
            return json.loads(advisor.request_data(payload)["messages"][-1]["content"])
        first = sent(bare)
        redraw = sent({**bare, "previous_result":{"stage":"register"}})
        self.assertEqual(first["public_projection"], redraw["public_projection"])
        self.assertNotIn("first_draft_guidance", redraw)
        self.assertNotIn("sources", redraw["public_projection"]["measured_dispatch"])
        self.assertNotIn("previous_result", bare)

    def test_rejected_excerpt_bound_without_registered_parent(self):
        from tempfile import TemporaryDirectory
        from runner.process import save
        with TemporaryDirectory(dir=ROOT/"temp") as tmp:
            work = Path(tmp)
            src = work/"normalized.json"
            save(src, {"files":[{"path":"generated.py","content":"x = 0\nT.clear(x)\n"}]})
            finding = {"file":"generated.py","line":2,"kind":"tile_fill_inside_parallel"}
            save(work/"kernel-precheck.json", {"normalized":ref(src),"findings":[finding]})
            feedback = {}
            joint.repair_context(feedback, {}, None, {}, work)
            self.assertEqual(feedback["rejected_excerpts"][0]["source"], "T.clear(x)")
            save(src, {"files":[]})
            with self.assertRaises(ValueError):
                joint.repair_context({}, {}, None, {}, work)

    def test_order_witness_reaches_first_source_and_edit(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        config=read(ROOT/"configs/source_generation_projection_order.json")
        strategy=config["model"]["generation_first_draft"]
        payload={"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}}
        first=joint.first_draft_context(payload,strategy)
        witness=first["public_projection"]["order_witness"]
        self.assertEqual([r["groups"] for r in witness["rows"]],[4,4,8])
        self.assertNotIn("probes",witness)
        self.assertNotIn("order_witness",joint.first_draft_context(payload,self.cfg["model"]["generation_first_draft"])["public_projection"])
        parent=SimpleNamespace(id="candidate")
        with patch("runner.device.assigned_pci_bus_id",return_value=witness["pci"]):
            feedback={}
            joint.repair_context(feedback,{"task":joint.worker.TASK},parent,config,ROOT/"temp")
        self.assertEqual(feedback["order_witness"],witness)
        with self.assertRaises(ValueError):
            joint.first_draft_context(payload,{**strategy,"order_witness":{**strategy["order_witness"],"sha256":"0"*64}})

    def test_compact_mapping_is_opt_in_and_preserves_public_evidence(self):
        cfg = self.cfg["model"]["generation_first_draft"]
        payload = {"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}}
        original = joint.first_draft_context(payload,cfg)
        guided = joint.first_draft_context(payload,{**cfg,"mapping":"scalar_output_owner_v1"})
        self.assertEqual(original["public_projection"],guided["public_projection"])
        self.assertNotIn("direct A/B loads",original["first_draft_guidance"])
        self.assertIn("direct A/B loads",guided["first_draft_guidance"])

    def test_public_tail_is_opt_in_and_bound(self):
        config=read(ROOT/"configs/source_generation_projection_order.json")
        option=config["joint_projection"]
        old=joint.specification(option,joint.worker.TASK,config["model"]["generation_public_projection"])
        expanded=joint.specification(dict(option,tail_sha256=ref(joint.TAIL)["sha256"]),joint.worker.TASK,config["model"]["generation_public_projection"])
        self.assertEqual(expanded["cases"][:-1],old["cases"])
        self.assertEqual(expanded["cases"][-1]["shape"],[6,3841,17664])
        with self.assertRaises(ValueError):
            joint.specification(dict(option,tail_sha256="0"*64),joint.worker.TASK,config["model"]["generation_public_projection"])

    def test_forward_k_diagnostic_requires_public_failure_and_binds_source(self):
        from types import SimpleNamespace
        source="import tilelang.language as T\n@T.prim_func\ndef kernel():\n    for k in T.serial(K):\n        acc = acc + A[k] * B[k]\n"
        parent=SimpleNamespace(id="model-only",manifest={"entry":"generated.py","files":{"generated.py":"bound-hash"}},files={"generated.py":source.encode()})
        feedback={"visible_counterexample":{"points":[{"shape":[6,3072,18432],"check":{"status":"numeric_fail"}}]}}
        joint.reduction_source_feedback(feedback,parent)
        actual=feedback["long_k_source_diagnostic"]
        self.assertEqual(actual["source_hashes"],parent.manifest["files"])
        self.assertEqual(actual["forward_K_sites"],[{"function":"kernel","line":4,"source":"for k in T.serial(K):"}])
        for shape,status in (([128,2048,512],"numeric_fail"),([6,3072,18432],"provisional_pass")):
            row={"visible_counterexample":{"points":[{"shape":shape,"check":{"status":status}}]}}
            joint.reduction_source_feedback(row,parent)
            self.assertNotIn("long_k_source_diagnostic",row)

    def test_new_first_draft_requires_both_routes_and_exposes_only_public_shapes(self):
        cfg=read(ROOT/"configs/source_generation_projection_order.json")["model"]["generation_first_draft"]
        cfg=dict(cfg,mapping="scalar_output_owner_v2",public_tail=ref(joint.TAIL))
        first=joint.first_draft_context({"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}},cfg)
        self.assertEqual(first["public_projection"]["shapes"][-1],[6,3841,17664])
        self.assertIn("cyclic",first["public_projection"]["implementation_requirements"]["measured_skinny_long_K"])
        self.assertIn("Emit both routes now",first["first_draft_guidance"])
        self.assertNotIn("parent_source",first)

    def test_scalar_v3_exposes_installed_api_without_kernel_body(self):
        cfg=read(ROOT/"configs/source_generation_projection_release.json")["model"]["generation_first_draft"]
        raw=joint.first_draft_context({"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}},dict(cfg,mapping="scalar_output_owner_v3"))
        facts=raw["public_projection"]["interface_observations"]
        self.assertIn("T.get_thread_binding()",facts["thread_binding"])
        self.assertIn("T.alloc_var",facts["private_state"])
        self.assertIn("grid",facts["grid_binding"])
        self.assertNotIn("parent_source",raw)

    def test_checked_policy_does_not_attribute_a_short_else_loop_to_long_failures(self):
        from types import SimpleNamespace
        source=("import tilelang.language as T\n@T.prim_func\ndef kernel():\n"
                "    if use_long:\n        for g in T.serial(groups):\n            part = 0\n"
                "    else:\n        for k in T.serial(K):\n            acc = acc + A[k] * B[k]\n")
        parent=SimpleNamespace(id="p",manifest={"entry":"generated.py","files":{"generated.py":"hash"}},files={"generated.py":source.encode()})
        feedback={"visible_counterexample":{"points":[{"shape":[6,3072,18432],"check":{"status":"numeric_fail"}}]}}
        joint.reduction_source_feedback(feedback,parent,check_loop_bounds=True)
        self.assertNotIn("long_k_source_diagnostic",feedback)

    def test_bounds_policy_preserves_its_api_observation_on_rewrite(self):
        cfg=read(ROOT/"configs/source_generation_projection_bounds.json")["model"]["generation_first_draft"]
        payload={"task":{"task_key":joint.worker.TASK},"public_projection":{"shapes":[]}}
        first=joint.first_draft_context(payload,cfg)
        repaired=joint.first_draft_context(dict(payload,previous_result={}),cfg)
        expected=first["public_projection"]["interface_observations"]["conditional_loop_bound"]
        self.assertEqual(repaired["public_projection"]["interface_observations"]["conditional_loop_bound"],expected)
        self.assertIn("rebound",expected)
