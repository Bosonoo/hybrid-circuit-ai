"""A coloured brush must reflect a physical selection without geometry leakage."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

from coloured_canvas import pixels
from draft_test import surface
from gamut_world import deck
import tint_world as wells
from postcard import instructions
import wave_school


class Brush(unittest.TestCase):
    def test_real_edges(self):
        xy=np.array([[[10,10],[20,10],[30,10],[40,10]]])
        vals=np.array([[[200,40,80],[20,18,10],[44,233,10],[40,99,112]]],np.uint8)
        a=SimpleNamespace(pos=torch.tensor([[[10.,10.],[20.,10.]],[[30.,10.],[31.,10.]],
                                           [[20.,10.],[20.,10.]],[[40.,10.],[40.,10.]]]),
                down=torch.tensor([[1,0],[1,0],[0,0],[1,0]],dtype=torch.bool),
                up=torch.tensor([[0,1],[0,1],[0,1],[0,0]],dtype=torch.bool))
        selected,colour=wells.pick(a,xy,vals,[5])
        self.assertEqual(selected.tolist(),[-1,2,-1,-1])
        self.assertEqual(colour.mul(255).round().byte().tolist(),[[0,0,0],[44,233,10],[0,0,0],[0,0,0]])
        board,_=surface("cpu",19,1)
        ink=torch.zeros(4,128,128,dtype=torch.bool)
        ink[:,15,14]=True
        st=SimpleNamespace(canvas=ink)
        rendered=[pixels(wells.brush(board,colour,q),st) for q in (True,False)]
        self.assertTrue(torch.equal(*rendered))
        self.assertTrue(torch.equal(rendered[0][:,:,15,14],colour))

    def test_balanced(self):
        for origin in (12510143,12530149):
            n=40
            _,goal,_,mix=deck(origin,n)
            _,loc,wheels,light,_=wells.panel(origin,mix,"cpu")
            app=wells.reference(wheels,light,goal,n)
            requests,labels=instructions(origin,n)
            self.assertTrue((app[:n]!=app[n:2*n]).any(1).all())
            self.assertEqual(requests[:n],requests[n:2*n])
            self.assertEqual(4*n,len(requests))
            self.assertEqual([10]*8,np.bincount([j for j,k in labels[:2*n]]).tolist())
            for i,(j,k) in enumerate(labels[:2*n]):
                idx=np.where(wheels[i%n]==goal[i])[0].item()
                wanted=loc[i%n,idx]+wave_school.reference(j,k)
                self.assertTrue((wanted>2).all() and (wanted<125).all())


if __name__=="__main__":
    unittest.main()
