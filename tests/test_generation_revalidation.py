import unittest
from runner.generation_revalidation import verdict

class RevalidationVerdict(unittest.TestCase):
    def setUp(self):
        self.cases=[dict(id="a",lifecycle=True),dict(id="b",lifecycle=False)]
        self.rows=[dict(id="a",check=dict(status="provisional_pass"),lifecycle=dict(status="provisional_pass")),
                   dict(id="b",check=dict(status="provisional_pass"))]
    def test_all_frozen_rows_and_required_lifecycle(self):
        self.assertTrue(verdict(list(reversed(self.rows)),self.cases))
        for invalid in [self.rows[:1],self.rows+self.rows[:1],
                        [self.rows[0],self.rows[0]], [dict(id="a",check=dict(status="provisional_pass")),self.rows[1]]]:
            self.assertFalse(verdict(invalid,self.cases))
    def test_compilation_numeric_and_unknown_results_fail_closed(self):
        for status in ["compile_error","numeric_fail","runtime_fail","reference_error","unknown"]:
            rows=[self.rows[0],dict(id="b",check=dict(status=status))]
            self.assertFalse(verdict(rows,self.cases))
    def test_lifecycle_failure_is_not_overruled_by_correct_first_output(self):
        self.rows[0]["lifecycle"]["status"]="interface_fail"
        self.assertFalse(verdict(self.rows,self.cases))

    def test_replay_must_have_zero_model_budget_and_immutable_source(self):
        from agent.generation_revalidation import check_model_budget
        check_model_budget(dict(model_call_budget=0,source_mutation=False))
        for wrong in [dict(model_call_budget=1,source_mutation=False),
                      dict(model_call_budget=0,source_mutation=True),{}]:
            with self.assertRaises(ValueError):check_model_budget(wrong)

    def test_named_replay_preserves_plan_and_creates_a_distinct_process_workspace(self):
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        from agent import generation_revalidation as replay
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);dest=root/"result";work=root/"work"
            dest.mkdir();(work/"frozen/runtime").mkdir(parents=True)
            (work/"frozen/runtime/a.py").write_text("original")
            (dest/"plan.json").write_text(json.dumps(dict(model_call_budget=0,source_mutation=False)))
            with patch.object(replay,"DEST",dest),patch.object(replay,"WORK",work):
                for name in ("../escape","a/b","",None):
                    with self.assertRaises(ValueError):replay.prepare_replay(name)
                new_dest,new_work=replay.prepare_replay("fresh01")
                self.assertEqual((new_dest/"plan.json").read_bytes(),(dest/"plan.json").read_bytes())
                self.assertEqual((new_work/"frozen/runtime/a.py").read_text(),"original")
                self.assertFalse((new_work/"direct-replay").exists())
