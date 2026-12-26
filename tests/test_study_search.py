import unittest
from agent.study_starts import schedule
from agent.study_search import frame


class Study(unittest.TestCase):
    def test_balanced(self):
        rows=schedule()
        self.assertEqual(len({(r["key"],r["index"]) for r in rows}),15)
        self.assertEqual(sum(r["shared"] for r in rows),6)
        self.assertEqual(len({tuple(r["arms"]) for r in rows}),4)
        for row in rows:
            self.assertEqual(set(row["arms"]),{"feedback","menu","fixed","blind"})

    def test_no_ambiguous_g0(self):
        for code in ["","def build(): pass\ndef build(): pass","def build(): return _study_g0()"]:
            with self.assertRaises(ValueError):
                frame("tail",code,"",[])
