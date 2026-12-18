"""Synthetic checks of preceding and current units at a focus transition."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
from types import SimpleNamespace

import torch
from scale_back import Travel,carried
from contract import Observation


class TestTravel(unittest.TestCase):
    def test_physical(self):
        g=torch.Generator().manual_seed(20380031)
        motion=torch.randn(128,2,generator=g)
        w=torch.tensor([16.,20.,24.,24.]*32)
        reliable=torch.tensor([True,True,True,False]*32)
        before=torch.zeros(128,7)
        before[:,2]=w
        before[:,5]=reliable
        got=carried(motion,before)
        expected=motion/torch.tensor([1.,1.25,1.5,1.]*32)[:,None]
        self.assertTrue(torch.equal(got,expected))

    def test_transitions(self):
        class Earlier:
            def observe_field(self,obs,st):
                return obs._replace(cursor=obs.cursor*.8,displacement=obs.displacement*.8),obs.pixels[:,0,0]
        class New(Travel,Earlier):
            pass
        for current in (16.,20.,24.,0.):
            prev=torch.tensor([[20.,30.,24.,.9,.1,1.,0.],[0,0,20.,.99,0,1.,0]])
            pixels=torch.full((2,3,1,16),current)
            z=torch.zeros(2,2)
            obs=Observation(pixels,z+10,z+6,z,z,z[:,0]+.02,z[:,0],torch.tensor([True,False]))
            seen,lens=New().observe_field(obs,SimpleNamespace(lens=prev))
            self.assertTrue(torch.equal(seen.displacement,torch.tensor([[4.,4.],[4.8,4.8]])))
            self.assertTrue(torch.equal(seen.cursor,z+8.))
            self.assertTrue(torch.equal(seen.pixels,pixels))
            self.assertTrue(torch.equal(lens,pixels[:,0,0]))
            self.assertTrue(torch.equal(obs.displacement,z+6.))


if __name__=="__main__":
    unittest.main()
