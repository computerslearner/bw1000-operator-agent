import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from optimization import generation_study as study
from agent import source_scoring
from runner.process import save


class GenerationStudyTests(unittest.TestCase):
    def row(self,budget,effective,seconds=3):
        return {"budget":budget,"effective_patch":effective,"valid_patch":True,
                "compile_passed":True,"correct":effective,"cost":{"response_seconds":seconds}}

    def test_selection_uses_effective_rate_then_latency_and_small_budget(self):
        rows=[self.row(2048,True,10),self.row(2048,False,2),
              self.row(4096,True,4),self.row(4096,True,4)]
        self.assertEqual(study.select_budget(rows)[0],4096)
        rows[-1]["effective_patch"]=False
        self.assertEqual(study.select_budget(rows)[0],4096)
        rows[0]["cost"]["response_seconds"]=2
        rows[1]["cost"]["response_seconds"]=2
        self.assertEqual(study.select_budget(rows)[0],2048)
        for row in rows:
            row["effective_patch"]=False
        self.assertEqual(study.select_budget(rows)[0],2048)

    def test_partial_results_do_not_divide_by_an_unobserved_arm(self):
        selected,arms=study.select_budget([self.row(2048,True)])
        self.assertEqual(selected,2048)
        self.assertEqual(arms["4096"]["trials"],0)

    def test_unknown_cost_is_never_treated_as_zero_latency(self):
        rows=[self.row(2048,True,None),self.row(4096,True,10)]
        selected,arms=study.select_budget(rows)
        self.assertEqual(selected,4096)
        self.assertEqual(arms["2048"]["unknown_response_calls"],1)
        self.assertIsNone(arms["2048"]["seconds_per_effective_patch"])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            save(root/"request.json",{})
            save(root/"request-state.json",{"status":"model_result_unknown","seconds":900})
            cost=study.model_cost(root)
            self.assertIsNone(cost["response_seconds"])
            self.assertEqual(cost["attempt_seconds"],900)
            self.assertEqual(cost["usage"],{})

    def test_completed_generation_is_recovered_without_model_admission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/"model.json"
            save(config,{"model":{}})
            save(root/"protocol.json",{})
            spec={"model_config":study.receipt(config),"generation_seed":17,"generation_attempt_budget":3,
                  "tasks":["fixture"]}
            runs=root/"runs"
            (runs/"one").mkdir(parents=True)
            path=runs/"one/generation.json"
            save(path,{"id":"one","status":"provisional_pass","model_calls":1,"attempts":[]})
            save(root/"generation-runs.json",{"fixture":"one"})
            with patch.object(study.generation,"RUNS",runs),patch.object(study,"model_slot") as slot:
                first=study.source_evaluation(root,spec,2048)
                second=study.source_evaluation(root,spec,2048)
            slot.assert_not_called()
            self.assertEqual(first,second)
            self.assertEqual(second["final_correct"],1)

    def test_failed_admission_does_not_loop_or_consume_a_model_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            config=root/"model.json"
            save(config,{"model":{}})
            save(root/"protocol.json",{})
            spec={"model_config":study.receipt(config),"generation_seed":17,"generation_attempt_budget":3,
                  "tasks":["fixture"]}
            runs=root/"runs"
            (runs/"one").mkdir(parents=True)
            save(runs/"one/generation.json",{"status":"awaiting_model","model_calls":0,"stage":"prepare"})
            save(root/"generation-runs.json",{"fixture":"one"})
            with patch.object(study.generation,"RUNS",runs),patch.object(
                    study,"model_slot",side_effect=TimeoutError("admission")) as slot:
                with self.assertRaises(TimeoutError):
                    study.source_evaluation(root,spec,2048)
            self.assertEqual(slot.call_count,1)

    def test_relative_scoring_workspace_is_resolved_before_docker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            report=root/"report.json"
            save(report,{})
            state={"spec":{"baseline":study.receipt(report),"limits":{"wall":60}},"started":0}
            seen=[]
            def stage(work,*args,**kwargs):
                seen.append(work)
                self.assertTrue(work.is_absolute())
                self.assertTrue(work.is_dir())
                return report,{}
            with patch.object(source_scoring,"run_stage",side_effect=stage):
                source_scoring.stage(state,root/"new/nested","capture","runner.profile",[],[],None)
            self.assertEqual(len(seen),1)


if __name__=="__main__":
    unittest.main()
