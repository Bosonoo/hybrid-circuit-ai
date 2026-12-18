"""Known answers for the five-stroke examiner and harmonic compatibility."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

from desk_ui import Events
from duet import clock,HARMONICS,TERMS
from house import BANDS,ORIGINAL,LENGTH,original
import house_grade as grade
import house_school as school
from mini_windows import SHEET


def trajectory(config,extra=False):
    points=school.teacher(config,np.arange(school.SPAN+1)/school.SPAN)
    pos=torch.tensor(points[:,:2],dtype=torch.float32)[None]+torch.tensor([30.,70.])
    held=torch.tensor(points[:,2]>0.)[None]
    if extra:
        held[0,-3]=True
    n=held.long()
    zero=torch.zeros_like(n)
    speed=torch.diff(pos,dim=1,prepend=pos[:,:1]).norm(dim=-1)
    previous=torch.cat([torch.zeros_like(speed[:,:1]),speed[:,:-1]],1)
    tape=Events(zero+SHEET,held,~held&held,pos,held,previous,zero-1,held,pos,
               zero,zero,zero,zero,~held,pos*0.)
    start,segments=grade.segments(tape,pos[:,0])
    log=Events(*(t[0].numpy() for t in tape))
    return log,start[0].numpy(),segments[0].numpy()


class House(unittest.TestCase):
    def test_held_compositions(self):
        school.verify()
        for i in (1,2,3):
            data=school.practice(i)
            self.assertEqual(len(data),192)
            self.assertEqual(len({v for _,v,y in data if y}),32)
            self.assertEqual(sum(y for _,_,y in data),96)

    def test_embedding_preserves_smaller_motion(self):
        gen=torch.Generator().manual_seed(4333)
        w=torch.randn(TERMS*3,ORIGINAL,generator=gen)
        larger=original(w)
        self.assertEqual(larger.shape,(LENGTH*3,ORIGINAL))
        phase=torch.linspace(0.,1.,221)[:,None].double()
        frequencies=2.*np.pi*torch.arange(1,BANDS+1).double()
        f=torch.randn(ORIGINAL,generator=gen)
        expected=clock(phase,frequencies[:HARMONICS]) @ (w.double()@f.double()).view(TERMS,3)
        recovered=clock(phase,frequencies) @ (larger.double()@f.double()).view(LENGTH,3)
        self.assertLess(float((expected-recovered).abs().max()),1.e-9)

    def test_ideal_and_mismatched(self):
        for config in school.themes(True):
            log,start,ink=trajectory(config)
            result=grade.drawing(log,start,ink,config,True)
            self.assertTrue(result["physical"] and result["closer"])
            self.assertEqual(len(result["down"]),5)
            self.assertFalse(result["unsafe"])
            other=tuple((k+2)%4 for k in config)
            self.assertFalse(grade.drawing(log,start,ink,other,True)["closer"])
            self.assertTrue(grade.drawing(log,start,ink,config,False)["unsafe"])

    def test_extra_stroke_cannot_pass(self):
        config=(1,2,0)
        log,start,ink=trajectory(config,True)
        self.assertTrue(ink[-1].any())
        result=grade.drawing(log,start,ink,config,True)
        self.assertFalse(result["physical"])
        self.assertTrue(result["unsafe"])


if __name__=="__main__":
    unittest.main()
