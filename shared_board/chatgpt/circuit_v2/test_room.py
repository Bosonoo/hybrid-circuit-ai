"""The desktop is a measurement, not a clamp or an oracle."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import contract as io
import room_world as env
from fit_room import calibrate
from vista import tint,landing,sample_mark
from room_test import AlignedPaper
import pane_world as panes
from read_reply import conversation
import paper_window as paper


class Fixture(unittest.TestCase):
    def test_guard_never_moves_a_pointer_into_a_window(self):
        glass,xy=env.texture(2,18431773,"cpu")
        xy=glass.place+torch.tensor([[125.,81.],[-18.,25.]])
        body=io.rest(xy)
        drive=io.Command(torch.ones(2,dtype=torch.bool),torch.tensor([[6.,0.],[-4.,0.]]),
                      torch.ones(2,3),body.keys,torch.zeros(2))
        result,inside,blocked=env.move(body,drive,glass)
        self.assertFalse(inside.any())
        self.assertTrue(blocked.all())
        self.assertFalse(result.buttons.any())
        self.assertTrue(torch.equal(result.cursor,xy+drive.velocity))

    def test_placement_and_chromatic_response(self):
        coeff,banks=calibrate(1)
        self.assertTrue(all(r["passed"] for r in banks))
        for condition in ("standard","grey"):
            glass,xy=env.texture(4,18451777,"cpu",condition)
            tile=torch.rand(4,3,128,128)
            desktop=env.screen(tile,glass,io.rest(xy))
            anchor=glass.place.float()-torch.tensor([[0.,20.]])
            mark=torch.cat((anchor,torch.tensor([[16.,1.,0.,1.]]).repeat(4,1)),1)
            drive=tint(sample_mark(desktop,mark),coeff)
            seen=landing(mark,drive)
            self.assertTrue(torch.equal(seen[:,:2],glass.place if condition=="standard" else anchor))
            self.assertTrue(seen[:,5].all())
            seen=landing(mark,drive*0.)
            self.assertTrue(torch.equal(seen[:,:2],anchor))

    def test_coverage_and_unrelated_placement_do_not_change_pixels(self):
        glass,xy=env.texture(4,18491789,"cpu")
        orig=torch.rand(4,3,128,128)
        desktop=env.screen(orig,glass,io.rest(xy))
        self.assertTrue(torch.equal(env.screen(orig,glass._replace(place=glass.place.flip(0)),
                                   io.rest(xy)),desktop))
        crop=env.crop(desktop,glass)
        self.assertTrue(((crop!=orig).sum((1,2,3))==27).all())

    def test_aligned_owner_keeps_the_physical_occlusion(self):
        pad=AlignedPaper("cpu")
        page=pad.image(conversation(4)[0][0],18731779)
        view,where=panes.board(page,18711829,"single")
        hand=io.rest(where+torch.tensor([[80.,66.]]))
        state=paper.Session((),hand,torch.zeros(4,48,dtype=torch.long),
                torch.zeros(4,dtype=torch.long),torch.full((4,),125,dtype=torch.long),
                torch.zeros(4,128,128),torch.zeros(4,dtype=torch.bool))
        obs,local,allowed=pad.observe(view,state)
        self.assertTrue(allowed.all())
        self.assertTrue(obs.pixels[:,:,65:68,79:82].eq(.5).all())
        self.assertTrue(obs.cursor.eq(torch.tensor([[80.,66.]])).all())
        self.assertTrue(torch.equal(local[:,17:57],obs.pixels[:,0,17:57]))


if __name__=="__main__":
    unittest.main()
