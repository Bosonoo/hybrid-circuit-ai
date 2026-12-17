"""Test the physical invariants of a direction readout."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import contract as io
from pen import bend


class Invariants(unittest.TestCase):
    def test_brake_and_speed(self):
        gen=torch.Generator().manual_seed(301013)
        volt=torch.rand(1024,5,generator=gen)
        hint=torch.randn(1024,2,generator=gen)
        mix=torch.linspace(0.,1.,1024)
        new=bend(volt,hint,mix)
        self.assertTrue((new>=0).all() and (new<=1.).all())
        self.assertTrue(torch.equal(volt[:,4],new[:,4]))
        self.assertTrue(torch.equal(volt,bend(volt,hint,mix*0)))
        before=io.limited(io.speed(volt)).norm(dim=1)
        after=io.limited(io.speed(new)).norm(dim=1)
        self.assertLess(float((before-after).abs().max()),2.e-6)

    def test_cancellation(self):
        volt=torch.tensor([[1.,0.,.5,.5,1.],[.5,.5,0.,1.,1.],[.5,.5,.5,.5,.5]])
        hints=torch.tensor([[-1.,0.],[0.,0.],[1.,1.]])
        after=bend(volt,hints,torch.tensor([.5,1.,1.]))
        self.assertTrue(torch.equal(io.speed(volt),io.speed(after)))
        self.assertTrue(torch.isfinite(after).all())


if __name__=="__main__":
    unittest.main()
