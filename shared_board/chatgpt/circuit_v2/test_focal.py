"""Optical recovery must track the physical image, not an examiner tag."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from fit_frame import calibrate
from focal import bins,optical,raw_area,WIDTHS
from focal_lab import fit,response
from focal_probe import show
from pane_field import HEIGHT,WIDTH


class Refocus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.marker,_=calibrate(1)
        cls.kernel,cls.levels,_=fit(1,cls.marker)
        cls.index=torch.stack([bins(k) for k in WIDTHS])

    def test_shift_and_constant_illumination(self):
        for k in (16,20,24):
            image=torch.ones(2,3,HEIGHT,WIDTH)
            view=torch.tensor([[17.,317.,k,0.],[WIDTH-8*k,HEIGHT-8*k,k,1.]])
            for j,(x,y,_,_) in enumerate(view.long().tolist()):
                image[j,:,y:y+8*k,x:x+8*k]=.125*(1+j)
            field=raw_area(image,view)
            self.assertTrue((field[0]==.125).all() and (field[1]==.25).all())
            results=optical(field,view[:,2].long(),view[:,3],self.index,self.kernel,self.levels)
            for x in results[1:3]:
                torch.testing.assert_close(x,results[0],atol=1e-6,rtol=0.)

    def test_mixed_resolution_no_rendering_token(self):
        g=torch.Generator().manual_seed(17461913)
        frame=torch.rand((5,128,128),generator=g)
        frame[:,:16,16:32]=(self.marker[0,0]>0).float()
        modes=[(16,"nearest"),(20,"bilinear"),(24,"nearest"),(20,"nearest"),(24,"bilinear")]
        extended=[]
        strength=[]
        for j,(k,m) in enumerate(modes):
            raw,tile=show(frame[j:j+1],k,m)
            extended.append(raw)
            strength.append(response(tile,self.marker,k))
        size=torch.tensor([k for k,m in modes])
        before,clean,after,drive=optical(torch.cat(extended),size,torch.cat(strength),
                                self.index,self.kernel,self.levels)
        self.assertEqual(drive.tolist(),[0.,1.,0.,0.,1.])
        for j in (0,2,3):
            self.assertTrue(torch.equal(after[j],before[j]))
        self.assertTrue(torch.equal(clean[0],before[0]))
        self.assertGreater((clean[2]-after[2]).abs().mean().item(),.02)
        self.assertLess((after-frame[:,None]).square().mean().sqrt().item(),2e-5)

    def test_peak_weight_is_bounded_and_continuous(self):
        size=torch.full((5,),20)
        a,b=self.levels[0]
        peaks=torch.tensor([1.,a,(a+b)*.5,b,0.])
        image=torch.zeros(5,3,192,192)
        *_,fraction=optical(image,size,peaks,self.index,self.kernel,self.levels)
        torch.testing.assert_close(fraction,torch.tensor([0.,0.,.5,1.,1.]),atol=.0001,rtol=0.)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
