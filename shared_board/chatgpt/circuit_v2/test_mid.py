"""Check the examiner itself on synthetic onsets and true split traces."""
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import numpy as np
import torch

import contract as io
from mature import RecentSpeed
from mid_grade import split_entry
import mid_ui
import mini_windows as ui
from pause_grade import trim
import pause_school as school
import pause_ui as app
import pause_world as world
from house_grade import segments
from test_pending import fixture


class Emit:
    def __init__(self,press):
        self.press=press

    def tick(self,obs,s):
        n=len(obs.cursor)
        z=lambda m:torch.zeros(n,m)
        pressure=z(5)
        pressure[:,0]=float(self.press)
        return io.Output(z(5),z(2),pressure,z(io.K+1),z(4),z(65)),s,None


class Mid(unittest.TestCase):
    @torch.no_grad()
    def test_only_real_ink_takes_time(self):
        n=8
        x=world.stories(school.CHECK)
        b=world.desktop(x,school.CHECK,"cpu")
        net=RecentSpeed(1).eval()
        body=io.rest(torch.full((n,2),50.))
        initial=app.start(SimpleNamespace(body=body,live=net.initial(n)))
        initial=initial._replace(window=initial.window+ui.SHEET,colour=b.paint[:,0].float()/255.)
        yes=mid_ui.Interrupted(Emit(True),b,initial)
        final,log=yes.run(b,initial,113)
        self.assertEqual(final.ticks.tolist(),list(mid_ui.STOPS)*2)
        self.assertTrue(yes.done.all() and final.body.buttons[:,0].bool().all())
        limited=trim(log,final.ticks)
        _,layers=segments(limited,body.cursor)
        self.assertTrue(torch.equal(layers.any(1),final.canvas))
        self.assertEqual(int(layers.sum()),n)
        self.assertTrue(torch.equal(limited.applied.long().sum(1),final.ticks))
        empty=mid_ui.Interrupted(Emit(False),b,initial)
        nothing,_=empty.run(b,initial,113)
        self.assertFalse(bool(nothing.canvas.any() or empty.done.any()))
        self.assertTrue((nothing.ticks==113).all())
        short,_=yes.run(b,initial,4)
        self.assertTrue((short.ticks==4).all() and not yes.done.any())

    def test_focus_does_not_restore_a_held_button(self):
        old,_=fixture()
        previous=old._replace(side=old.side+1,anchor=old.anchor+11)
        current=SimpleNamespace(body=io.rest(old.body.cursor),live=object())
        restored=mid_ui.return_to_canvas(previous,current)
        self.assertIs(restored.live,current.live)
        self.assertIs(restored.body,current.body)
        self.assertIs(restored.raster,old.raster)
        self.assertEqual(restored.side.item(),0)
        self.assertEqual(restored.anchor.item(),-1)
        current.body.buttons[:,0]=1.
        with self.assertRaises(AssertionError):
            mid_ui.return_to_canvas(previous,current)

    def test_reentry_before_and_after_are_required(self):
        goal=np.array([15.,12.])
        a=SimpleNamespace(applied=np.array([0,0,1,1,0]),after=np.tile(goal,(5,1)),
                          speed=np.zeros(5))
        before=a.after.copy()
        self.assertTrue(split_entry(a,before,goal)[0])
        before[1,0]+=1.501
        self.assertFalse(split_entry(a,before,goal)[0])
        before[1]=goal
        a.speed[2]=.301
        self.assertFalse(split_entry(a,before,goal)[0])
        a.speed[2]=0.
        a.after[2,0]+=1.501
        self.assertFalse(split_entry(a,before,goal)[0])
        a.applied[:]=0
        self.assertEqual(split_entry(a,before,goal),(False,None,None))


if __name__=="__main__":
    unittest.main()
