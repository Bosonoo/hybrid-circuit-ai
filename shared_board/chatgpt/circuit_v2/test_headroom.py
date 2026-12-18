"""Synthetic electrical equivalence and deliberately overfilled charges."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import unittest
import headroom as h


class HeadroomTest(unittest.TestCase):
    def test_equivalent(self):
        x=torch.randn(2,30,8,generator=torch.Generator().manual_seed(711))*.12
        for arm in h.ARMS:
            n=h.c.Bank(arm,1)
            n.readout[:-1,0]=1.
            y,a=h.examine(n,x,"native")
            z,b=h.examine(n,x,"quarter")
            self.assertTrue(torch.equal(a,b*4))
            self.assertTrue(torch.equal(y,z))
            self.assertTrue(torch.equal(n(x)[0],y))

    def test_limited(self):
        n=h.c.Bank("charge",3)
        x=n.projection[0][None,None,:].repeat(3,180,1)
        native=h.examine(n,x,"native")[1]
        reduced=h.examine(n,x,"quarter")[1]
        self.assertEqual(native.abs().max().item(),1.)
        self.assertLess(reduced.abs().max().item(),.5)


if __name__=="__main__":
    unittest.main()
