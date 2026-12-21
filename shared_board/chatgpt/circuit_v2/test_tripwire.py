"""Unit tests for the pre-light imprint and matched scoring."""
import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tripwire as t
from marginalia_cell import fit


class Trace(unittest.TestCase):
    def test_uncommitted(self):
        x=t.challenge([11,14,15],[35],dict(ids=[11,14,15],reason="end"))
        y=t.challenge([11,14,15],[99],dict(ids=[11,46,19,44],reason="limit"))
        self.assertEqual((x["one"],x["imprint"]),(y["one"],y["imprint"]))
        self.assertNotEqual(x["four"],y["four"])
        self.assertNotEqual(x["exchange"],y["exchange"])
        self.assertEqual(t.challenge([],[],dict(ids=[],reason="end"))["one"],0.)

    def test_rails(self):
        self.assertTrue(np.array_equal(t.trace([33,10]),t.CODE[33]*.5+t.CODE[10]*.25))
        self.assertTrue(np.all(abs(t.trace([10]*200))<=1.))
        self.assertAlmostEqual(t.match(t.trace([103]),t.trace([103])),1.)
        self.assertTrue(np.all(t.trace([])==0.))
        with self.assertRaises(AssertionError):
            t.trace([1,2])

    def test_ridge(self):
        x=torch.randn(336,7,dtype=torch.float64,generator=torch.Generator().manual_seed(9))
        gains=torch.tensor([1,-1,0]*112)
        self.assertEqual(fit(x,gains),t.fit(x,gains))
        xx=torch.cat((x,x[:,0:1]*0.),dim=-1)
        self.assertAlmostEqual(t.fit(xx,gains)[-2],0.)
        self.assertTrue(torch.allclose(t.project(x,t.fit(x,gains)),t.project(xx,t.fit(xx,gains))))

    def test_credits(self):
        a=dict(active=1,direct=0,available=1,risk=0,strict=1,one_look=1,one_right=1,
               j=0,panel="word",shared=1,distinct=1,piece=0,certain_miss=1,original_look=0,
               exchange_look=0,original_right=0,one_stale=0,match=-.05)
        b=dict(a,direct=1,available=0,risk=1,strict=0,one_right=0,original_right=1,match=.97)
        z=t.summarize([a,b],"one")
        self.assertEqual((z["repair"],z["spoiled"],z["strict"],z["net"],z["lost"]),(1,1,1,0,1))
        self.assertEqual(z["fewer"],1)


if __name__=="__main__":
    unittest.main()
