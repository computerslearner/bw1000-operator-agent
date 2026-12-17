import json
import tempfile
import unittest
from pathlib import Path

from agent.cooperative_cost import Ledger,handoff_key


class CostEvidence(unittest.TestCase):
    def test_nested_elapsed_and_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'cost.jsonl';ledger=Ledger(p);ledger.context=dict(task='test',arm='B')
            with ledger.span('task'):
                with self.assertRaises(ValueError):
                    with ledger.span('compile'):raise ValueError('expected failure')
            rows=[json.loads(s) for s in p.read_text().splitlines()]
            self.assertEqual(rows[0]['status'],'failed')
            self.assertEqual(rows[0]['parent_span'],rows[1]['id'])
            self.assertLessEqual(rows[0]['seconds'],rows[1]['seconds'])
            self.assertEqual(rows[1]['context'],dict(task='test',arm='B'))
            self.assertIsNone(rows[1]['parent_span'])

    def test_handoff_reuse_requires_all_bindings(self):
        keys=('task_hash','inputs','device','environment_id','environment_record','scoring_image',
              'timing_protocol_id','launch_binding','plan','shape_set_sha256','tolerance_record','precision_settings')
        report={k:k for k in keys};base=handoff_key(report,'s','m','p')
        for k in keys:
            with self.subTest(field=k):
                self.assertNotEqual(base,handoff_key({**report,k:'changed'},'s','m','p'))


if __name__=='__main__':unittest.main()
