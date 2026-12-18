"""A peak permutation is not evidence for moving."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import unittest
import torch
from chipview import cancel,energy,opposition
import house_school as school
from word_world import sheet
from paper_window import Pad


class Optics(unittest.TestCase):
    def test_permute(self):
        peaks=torch.zeros((1,10,6))
        peaks[0,:,0]=torch.arange(10).remainder(5)*4.+105.5
        peaks[0,:,3]=.0625
        order=torch.randperm(10,generator=torch.Generator().manual_seed(71))
        self.assertEqual(opposition(peaks).item(),1.)
        self.assertTrue(torch.equal(opposition(peaks),opposition(peaks[:,order])))
        peaks[0,4::5,3]=0.
        self.assertEqual(opposition(peaks).item(),0.)

    def test_opponent_only(self):
        x=torch.rand(2,3,10,10,generator=torch.Generator().manual_seed(123))
        old=x.clone()
        y=cancel(x,torch.tensor([True,False]))
        self.assertTrue(torch.equal(x,old))
        self.assertTrue(torch.equal(x[1],y[1]))
        self.assertTrue(torch.equal(y[0,0],y[0,2]))
        self.assertTrue(torch.equal(x[:,1],y[:,1]))
        self.assertTrue(torch.equal(x[:,0]+x[:,2],y[:,0]+y[:,2]))

    def test_marker(self):
        pages=sheet(Pad("cpu"),[q[0] for q in school.practice(1)[:8]],143)
        x=pages.frame[:,None].expand(-1,3,-1,-1)
        f,p=energy(x)
        self.assertTrue((p>.02**2).all())
        self.assertTrue(((f @ f[0]).square()>.99).all())
        self.assertTrue((energy(x*0.+.43)[1]<.02**2).all())


if __name__=="__main__":
    unittest.main()
