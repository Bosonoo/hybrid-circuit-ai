"""Analytic checks of the phase expansion and interruption reference."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch

from arrive import offset
from duet import D,clock
from fit_land import solve
from house import BANDS,LENGTH
from land import adjustment,Entry


class Landing(unittest.TestCase):
    def test_design_matrix_matches_runtime_product(self):
        rng=torch.Generator().manual_seed(817)
        z=torch.randn(94,5,generator=rng)
        f=torch.randn(94,3,generator=rng)
        y=torch.randn(94,2,generator=rng)
        x=(z[:,:,None]*f[:,None,:]).flatten(1).double()
        expected=x @ torch.linalg.solve(x.T@x+.01*torch.eye(x.shape[1],dtype=x.dtype),x.T @ y.double())
        predicted=((f@solve(z,f,y).T).view(94,5,2)*z[:,:,None]).sum(1)
        self.assertTrue(torch.allclose(predicted,expected.float(),rtol=1.e-5,atol=1.e-6))

    def test_interrupted_point_is_not_corrected(self):
        rate=torch.arange(1,BANDS+1)*6.28
        zero=lambda x:torch.zeros(len(x),LENGTH*4)
        weights=torch.zeros(3,2*LENGTH)
        weights[:,0]=2.
        dummy=SimpleNamespace(form=zero,spectrum=rate,entry=lambda f:weights)
        st=SimpleNamespace(arm=SimpleNamespace(features=torch.zeros(3,8)),
                     slow=torch.zeros(3,D+6),pause=SimpleNamespace(resumed=torch.tensor([[0.],[1.],[1.]])),
                     stitch=torch.tensor([[1.,3.,4.],[1.,-5.,6.],[0.,0.,0.]]))
        self.assertTrue(torch.equal(offset(dummy,st),torch.zeros(3,2)))
        z=clock(torch.zeros(3,1),rate)
        self.assertTrue(torch.equal(adjustment(z,weights),torch.tensor([[2.,0.]]*3)))
        self.assertTrue(torch.equal(Entry.arrival_error(dummy,st),torch.tensor([[2.,0.],[-5.,6.],[2.,0.]])))


if __name__=="__main__":
    unittest.main()
