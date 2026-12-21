import unittest
import torch
from selfread_cases import ASK,cases,pairs
from selfread_run import replace


class Check(unittest.TestCase):
    def test_corpus(self):
        tests,mark=cases()
        self.assertEqual(len(ASK),3)
        self.assertEqual(sum(map(len,tests.values())),48)
        self.assertEqual(len(mark),64)

    def test_visibility(self):
        def example(j,scene,seen,eligible=True):
            return dict(j=j,image=scene,eligible=eligible,direct=int(seen),offered=1)
        rows=[example(4,2,True),example(3,1,True),example(2,1,False),
              example(1,2,True),example(0,2,False,False)]
        self.assertEqual(pairs(rows),[(3,2)])
        self.assertEqual(pairs(rows+[example(5,2,False)]),[(1,5),(3,2)])

    def test_only_strength(self):
        a,b=torch.rand(2,1,110)
        c=replace(a,b)
        self.assertTrue(torch.equal(c[:,98:],b[:,98:]))
        self.assertTrue(torch.equal(c[:,:98],a[:,:98]))
        self.assertTrue(torch.equal(replace(a,a),a))
