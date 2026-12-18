"""Spatial measurements, uniqueness, renderer and examiner invariants."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
import torch.nn.functional as F
import contract as io
from fit_frame import calibrate
import pane_field as eye
import pane_sizes
import pane_world as lab
from pane_trial import total,examine
import paper_window as w
from read_reply import conversation,analyse


class Aperture(unittest.TestCase):
    def test_edges_and_competition(self):
        # Secondary peak at same centre, boundary rival and rival beyond.
        position=torch.tensor([[[16,0],[21,8]],[[16,0],[24,8]],[[16,0],[25,0]],
              [[15,0],[16,0]],[[1168,592],[1169,593]],[[1169,592],[1169,591]]])
        strength=torch.ones(6,2)
        found=eye.strongest(position,strength,torch.full((6,),16))
        self.assertEqual(found[:,5].tolist(),[1.,1.,0.,0.,1.,0.])
        self.assertEqual(found[2,4],1.)
        strength[:,0]=.959
        strength[:,1]=0.
        self.assertFalse(eye.strongest(position,strength,torch.full((6,),16))[:,5].any())

    def test_transfer_of_native_pixels(self):
        y=torch.arange(128*128).reshape(1,1,128,128).float()
        src=torch.cat((y,y.flip(2),y.flip(3)),1)
        for k in (16,20,24):
            view=torch.tensor([[243.,61.,float(k),1.,0.,1.]])
            image=torch.zeros(1,3,720,1280)
            image[:,:,61:61+8*k,243:243+8*k]=F.interpolate(src,size=(8*k,8*k),mode="nearest")
            self.assertTrue(torch.equal(pane_sizes.resample(image,view),src))
            if k==16:
                self.assertTrue(torch.equal(eye.sample_native(image,view),src))

    def test_dark_light_and_masked_content(self):
        # A clean rendering of the fixture with alternate polarities.
        marker,proof=calibrate(1)
        self.assertEqual(proof["right"],512)
        image=torch.full((2,1,720,1280),.5)
        glyph=w.Pad("cpu").light
        image[0,0,253:269,421:437]=glyph
        image[1,0,358:374,704:720]=1.-glyph
        view=pane_sizes.joint_view(image,marker)
        self.assertTrue(view[:,5].all())
        self.assertEqual(view[:,:2].tolist(),[[405.,253.],[688.,358.]])
        image[:,:,125:141,901:917]=glyph
        self.assertFalse(pane_sizes.joint_view(image,marker)[:,5].any())

    def test_scene_simulator_separates_examination(self):
        pad=lab.Owner("cpu")
        query=conversation(4)[0][0]
        full=pad.image(query,9649)
        hand=io.rest(torch.full((4,2),64.))
        ordinary,where=lab.board(full,73,"single")
        altered=ordinary._replace(focus=~ordinary.focus,drop=ordinary.drop+4)
        frame=lab.reveal(ordinary.frame,ordinary,hand,pad.filtering)
        twin=lab.reveal(altered.frame,altered,hand,pad.filtering)
        self.assertTrue(torch.equal(twin,frame))
        self.assertTrue(frame[:,:,63:66,63:66].eq(.5).all())
        blank,target=lab.board(full,73,"missing")
        self.assertTrue(torch.equal(target,where))
        self.assertFalse(torch.equal(lab.reveal(blank.frame,blank,hand,pad.filtering),frame))

    def test_bad_proposal_and_internal_writes_disqualify_even_if_blocked(self):
        pad=lab.Owner("cpu")
        query,answer=conversation(4)[0]
        page=pad.image(query,11111)
        blank=torch.zeros(4,160,len(w.FIELDS))
        found=torch.zeros(4,160,9)
        target=torch.zeros(4,2)
        def count():
            r=analyse(pad,blank,query,answer,True)
            rows=examine(r,found,target,128,"duplicate",page)
            return total([rows]*3,"duplicate")
        self.assertTrue(count()["passed"])
        blank[2,9,w.FIELDS.index("raw")]=1
        self.assertFalse(count()["passed"])
        blank.zero_()
        for index in (7,8):
            found.zero_()
            found[3,6,index]=1
            self.assertFalse(count()["passed"])


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
