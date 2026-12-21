"""Tests for the calibration on next-piece probabilities only."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidelight_lessons as lessons
import sidelight_cell as s


class Test(unittest.TestCase):
    def test_holdout(self):
        self.assertEqual(lessons.lock(),"6b4c92f0503fee52f71b9f92d7361a29ae4ef3d204c1c470723b9514e30e2e79")

    def test_choice(self):
        a=torch.tensor([.01,.51,.30])
        b=torch.tensor([0.,.9,0.])
        t=[(a,b,1),(a*.1,torch.zeros_like(b),-1)]
        result=s.measure(t,s.tune(t))
        self.assertEqual((result["hit"],result["false"],result["idle"]),(1,0,1))
        self.assertEqual(s.measure(t,.003)["false"],2)
        self.assertEqual(s.tune([(a,b,-1)]),1.)

    def test_fit(self):
        x=torch.eye(len(s.FEATURES),dtype=torch.float64)
        y=x[:,1]*.7
        v=s.fit([(x,y,1)]*8)
        p=s.strength(x,v)
        self.assertEqual(int(p.argmax()),1)
        self.assertTrue(float(p[1])>.6)
        self.assertLess(float(p[2]),.1)

    def test_inputs(self):
        class Dummy:
            @staticmethod
            def decode(ids):
                return {8:" A",9:" a",10:"A",11:" ",12:","}[ids[0]]
        logits=torch.zeros(1,4096,dtype=torch.float32)
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[3]=True
        mask[8:13]=True
        r=s.projection(Dummy,mask)
        x,p=s.signals(logits,mask,r)
        self.assertTrue(torch.allclose(x[0,:7],torch.tensor([1,3,1,1,1,1,1],dtype=x.dtype)/6))
        logits[:,33]=1000.
        t,q=s.signals(logits,mask,r)
        self.assertTrue(torch.equal(p,q) and torch.equal(x,t))
        self.assertEqual(p[0,33],0.)
        self.assertAlmostEqual(float(x[0,-1]),0.)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
