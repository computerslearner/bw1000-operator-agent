from pathlib import Path
import unittest
from unittest.mock import patch
from agent import exploration_release as release


class Assembly(unittest.TestCase):
    def test_priority_and_proof(self):
        a,b=Path("first"),Path("second")
        def audit(folder,key,arm):
            cid=folder.parts[0]+arm
            return dict(release="root",device=dict(pci_bus_id="gpu")),[
                dict(candidate=cid,phase="timed",origin="model_source",graph=cid)]
        def read(path):
            cid=path.parts[0]+path.parts[2]
            return dict(final=cid,screened=cid,comparison={})
        with patch.multiple(release,audit=audit,read=read,bound=str,receipt=str), \
             patch.object(release,"compare",return_value=dict(status="gain")) as compare:
            hits=release.select("root",[a,b],"tail",dict(final="base"))
            self.assertEqual([h[0] for h in hits],["firstfeedback","firstblind","secondfeedback","secondblind"])
            self.assertEqual(compare.call_count,4)
            compare.return_value=dict(status="flat")
            with self.assertRaises(ValueError):
                release.select("root",[a,b],"tail",dict(final="base"))

    def test_merge_and_wrong_dispatch(self):
        original="def build(*dims):\n    return 0\n"
        def branch(n):
            return f"def f{n}():\n    return {n}\ndef build(*dims):\n    if dims == ({n},):\n        return f{n}()\n    return 0\n"
        text=release.combine(original,[([1],branch(1)),([2],branch(2))])
        self.assertEqual(text.count("def build"),1)
        self.assertIn("return f2()",text)
        with self.assertRaises(ValueError):
            release.combine(original,[([1],branch(2))])
