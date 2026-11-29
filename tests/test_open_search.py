import tempfile
import unittest
from pathlib import Path

from optimization.search_protocol import Proposal, Ledger, BudgetStop, BestSelector


class SearchProtocolTests(unittest.TestCase):
    def test_candidate_identity_includes_execution_plan_and_validates_input(self):
        plan={"strategy":"source","block":256,"threads":128,"tile":None}
        a=Proposal("a"*64,"b"*64,plan,"snapshot")
        b=Proposal("a"*64,"b"*64,{**plan,"threads":64},"snapshot")
        self.assertNotEqual(a.key,b.key)
        with self.assertRaises(ValueError):Proposal("bad","b"*64,plan,"snapshot")
        with self.assertRaises(ValueError):Proposal("a"*64,"b"*64,{**plan,"threads":0},"snapshot")

    def test_unknown_cost_is_preserved_and_receipts_are_not_charged_twice(self):
        ledger=Ledger()
        ledger.record("x",{"seconds":2,"model_tokens":None})
        ledger.record("x",{"seconds":2,"model_tokens":None})
        ledger.record("y",{"seconds":3,"model_tokens":4})
        self.assertEqual(ledger.summary()["process_seconds"],5)
        self.assertEqual(ledger.summary()["unknown_model_usage"],1)
        with self.assertRaises(ValueError):ledger.record("x",{"seconds":7,"model_tokens":None})

    def test_stopping_and_selection_use_only_valid_observations(self):
        history=[{"status":"failed","wall_geomean_us":None},
                 {"status":"provisional_pass","wall_geomean_us":8},
                 {"status":"unknown","wall_geomean_us":1}]
        self.assertTrue(BudgetStop(3).stop(history,2))
        self.assertEqual(BestSelector().select(history)["wall_geomean_us"],8)


class OpenEngineTests(unittest.TestCase):
    def setup_run(self, root):
        from agent.source_scoring import receipt
        from runner.process import save
        baseline=Path(root)/"baseline.json"
        save(baseline,{"source_candidate_id":"a"*64})
        plan={"strategy":"source","block":256,"threads":128,"tile":None}
        proposals=[Proposal("a"*64,"b"*64,plan,"snapshot"),
                   Proposal("a"*64,"b"*64,plan,"snapshot"),
                   Proposal("c"*64,"d"*64,plan,"snapshot")]
        return receipt(baseline),proposals

    def test_duplicate_source_is_free_and_resume_does_no_work(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from optimization.open_search import run
        import json
        with tempfile.TemporaryDirectory() as tmp:
            baseline,items=self.setup_run(tmp)
            calls=[]
            class Observer:
                def observe(self, proposal, work):
                    calls.append(proposal.key)
                    return {"status":"provisional_pass","wall_geomean_us":5,"costs":{}}
            adapter=SimpleNamespace(contract_descriptor=lambda:{"task_hash":"t"})
            filt=SimpleNamespace(check=lambda p:None)
            kwargs=dict(task="task",baseline=baseline,proposals=items,budget=3,observer=Observer(),candidate_filter=filt)
            with patch("optimization.open_search.get_task_adapter",return_value=adapter):
                path=run(Path(tmp)/"search",**kwargs)
                first=path.read_bytes()
                run(Path(tmp)/"search",**kwargs)
                self.assertEqual(path.read_bytes(),first)
                self.assertEqual(len(calls),2)
                result=json.loads(first)
                self.assertEqual([r["status"] for r in result["attempts"]],["provisional_pass","duplicate","provisional_pass"])
                self.assertEqual(result["budget_prefixes"][0]["requested_budget"],3)
                with self.assertRaisesRegex(ValueError,"identity"):
                    run(Path(tmp)/"search",**{**kwargs,"budget":4})

    def test_lost_observation_stops_and_never_blindly_redispatches(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from optimization.open_search import run
        import json
        with tempfile.TemporaryDirectory() as tmp:
            baseline,items=self.setup_run(tmp)
            calls=[]
            class Observer:
                def observe(self, proposal, work):
                    calls.append(1);raise OSError("lost completion")
            kwargs=dict(task="task",baseline=baseline,proposals=items,budget=3,
                        observer=Observer(),candidate_filter=SimpleNamespace(check=lambda p:None))
            with patch("optimization.open_search.get_task_adapter",return_value=SimpleNamespace(contract_descriptor=lambda:{"task_hash":"t"})):
                path=run(Path(tmp)/"search",**kwargs)
                run(Path(tmp)/"search",**kwargs)
            result=json.loads(path.read_bytes())
            self.assertEqual(result["status"],"unknown")
            self.assertEqual(len(calls),1)
            self.assertEqual(result["cost"]["unknown_process_durations"],1)
