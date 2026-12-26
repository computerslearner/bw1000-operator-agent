import ast
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent.reduce_search import validate_graph
from agent.reduce_stream import configure, propose, slot_lines
from optimization.reduce_schedule import ADD, LOAD, THREADS, decode, emit, encode, fixed


class ScheduleTests(unittest.TestCase):
    def test_slot_coverage(self):
        from itertools import product
        tags = set()
        for values in product(*(range(i+1) for i in range(8))):
            slots = {f"p{i}":value for i,value in enumerate(values)}
            tags.add(encode("half",slot_lines(slots)))
        self.assertEqual(len(tags),40320)
        for bad in (None,{},dict(slots,p2=3),dict(slots,p2=True),dict(slots,p1=-1)):
            with self.assertRaises(ValueError):
                slot_lines(bad)

    def test_order_dependencies_and_bounds(self):
        for layout, lanes in THREADS.items():
            for batch in (1,2,4,8):
                tag = fixed(layout,batch)
                kind, statements = decode(tag)
                self.assertEqual(encode(kind,statements),tag)
                source = emit(tag)
                ast.parse(source)
                self.assertEqual(source.count("T.shfl_xor"),6)
                self.assertEqual("T.sync_threads" in source, layout != "fold")
                columns = [t*8+side*512+j+tile*1024 for t in range(lanes)
                           for side in range(128//lanes) for j in range(8) for tile in range(8)]
                self.assertEqual(sorted(columns),list(range(8192)))
                case = {"graph":{"calls":[{"grid":[2048,1,1],"block":[lanes,1,1]}]}}
                validate_graph({"2048x8192":{}},{"2048x8192":case},{},{"L04":tag})

    def test_rejects_unknown_or_changed_arithmetic(self):
        for lines in (ADD+LOAD, LOAD+ADD[::-1], LOAD+ADD[:-1], LOAD+ADD[:-1]+ADD[:1],
                      LOAD+ADD[:-1]+("y[row,0] = 0",)):
            with self.assertRaises(ValueError):
                encode("mirror",list(lines))
        for name in ("stream_fold_01234567abcdefg0","stream_half_01234567bacdefgh",
                     "stream_mirror_01234567abcdefgh\n","stream_fold_0","stream_bad_01234567abcdefgh"):
            with self.assertRaises(ValueError):
                emit(name)
        with self.assertRaises(ValueError):
            configure({},{"source_sha256":"unknown"})

    @patch("agent.reduce_stream.model_slot")
    @patch("agent.reduce_stream.Advisor")
    def test_model_proposal_and_rejection(self,advisor,slot):
        plan = {"menu":["half"],"fixed":False,
                "facts":{"L04":{"shape":[2048,8192],"wall_us":29,"kernel_us":28}},
                "diagnosis":{"shapes":{"L04":{"prompt":{"l2_hit_pct":1.5}}}}}
        with TemporaryDirectory() as folder:
            (Path(folder)/"model").mkdir()
            for lines,valid in ((LOAD[::-1]+ADD,True),(ADD+LOAD,False)):
                advisor.return_value.propose.return_value = ({"reason":"test","lines":list(lines)}, {})
                result = propose(Path(folder),{"model":{}},plan,[],1000)
                if valid:
                    self.assertEqual(result,{"L04":"stream_half_76543210abcdefgh"})
                else:
                    self.assertEqual(result,{})
