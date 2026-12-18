"""Optional opening support can only be inferred from practice data."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from types import SimpleNamespace
import unittest
import torch
from origin_support import discover
from origin_school import material
from origin_test import FIXED
from fit_say import cases
import say_school
import say_challenge


class Optional(unittest.TestCase):
    def test_matching_labels_and_two_witnesses(self):
        # 1 can be omitted before 2 and 3. 4 never appeared initially.
        b=torch.tensor([[1.,2.],[2.,0.],[1.,3.],[3.,0.],[1.,4.],[4.,0.]])[:,:,None]
        t=SimpleNamespace(length=torch.tensor([2,1,2,1,2,1]),label=torch.tensor([1,1,1,1,1,2]))
        extra,report=discover(b,t,1,set())
        self.assertEqual([float(x) for x in extra],[4.])
        self.assertEqual(report["prefixes"],1)
        self.assertEqual(discover(b,t,1,{3})[0],[])
        self.assertEqual(discover(b,t,1,{4})[0],[])
        self.assertEqual(discover(b,t,2,set())[0],[])

    def test_data_unique_and_disjoint(self):
        base=cases()
        base["clash"]=say_challenge.build()
        groups,counts=material(base)
        self.assertEqual({k:say_school.fingerprint(g) for k,g in groups.items()},FIXED)
        self.assertEqual(counts["yes_kept"],228)
        self.assertEqual(counts["no_kept"],228)
        old={q.casefold() for rows in base.values() for q,*_ in rows}
        unseen={q.casefold() for rows in groups.values() for q,*_ in rows}
        self.assertEqual(len(unseen),456+1024)
        self.assertFalse(old&unseen)
        self.assertTrue(all(0<len(s)<=47 for s in unseen))


if __name__=="__main__":
    unittest.main()
