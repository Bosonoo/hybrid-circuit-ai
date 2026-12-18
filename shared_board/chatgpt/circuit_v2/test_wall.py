"""Guard against timing shortcuts and small changes to keyboard delivery."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import checkpoint as ck
import contract as io
import paper_window as pad
import room_world as room
import two_ui
import wall_clock as clock


class Deterministic:
    def initial(self,n):
        return torch.zeros(n,1)

    def tick(self,obs,st):
        n=len(st)
        keys=torch.zeros(n,1+io.K)
        keys[:,1]=1.
        output=io.Output(torch.zeros(n,5),torch.zeros(n,2),torch.zeros(n,5),keys,
                         torch.zeros(n,4),torch.zeros(n,65))
        return output,st+1,SimpleNamespace(optical=torch.zeros(n,12))


class FullScene(unittest.TestCase):
    def test_same_observation_dimensions_on_all_surfaces(self):
        policy=Deterministic()
        a,b=map(clock.deck,(0,2))
        self.assertTrue(torch.equal(a.start,b.start))
        for j,(x,y) in enumerate(zip(a.surfaces,b.surfaces,strict=True)):
            if j==3:
                continue
            s=pad.initial(policy,x)._replace(body=io.rest(a.start),t=torch.tensor([8]))
            u=a.pad.observe(x,s)[0]
            v=b.pad.observe(y,s)[0]
            self.assertEqual(u.pixels.shape,(1,3,720,1280))
            self.assertEqual(torch.equal(u.pixels,v.pixels),j!=2)
        world=a.surfaces[3]
        self.assertEqual(clock.fingerprint(world),clock.fingerprint(b.surfaces[3]))
        before=two_ui.start(s)
        frame=room.observe(world,before)
        self.assertEqual(frame.pixels.shape,(1,3,720,1280))
        out,nxt,_=policy.tick(frame,before.live)
        command=io.propose(out,before.body)
        new,blocked=clock.graphics(world,before,nxt,command)
        self.assertTrue(bool(blocked))
        self.assertFalse(new.body.keys.any())
        self.assertFalse(new.canvas.any())
        self.assertTrue(torch.equal(new.body.cursor,before.body.cursor))
        self.assertEqual(clock.LENGTH,1886)

    def test_physical_echo_matches_independent_evaluator(self):
        policy=Deterministic()
        paper=pad.Pad("cpu")
        screen=paper.image(["Find it."]*8,17292021,drop=True)
        s=pad.initial(policy,screen)
        for _ in range(22):
            frame,glyph,allowed=paper.observe(screen,s)
            out,nxt,_=policy.tick(frame,s.live)
            x=clock.letters(paper,screen,s,glyph,allowed,nxt,io.propose(out,s.body))
            y,_=pad.advance(policy,paper,screen,s)
            self.assertEqual(ck.differences(x,y),0.)
            s=x
        self.assertEqual(clock.displayed(s),"aa")
        self.assertTrue(s.missed.any())

    def test_distribution_includes_misses(self):
        stats=clock.summary([(1.,1.,1.,3.),(3.,40.5,.5,44.)])
        self.assertEqual(stats["host"]["missed"],1)
        self.assertEqual(stats["host"]["over40"],1)
        self.assertEqual(stats["including_render"]["worst"],44.)


if __name__=="__main__":
    unittest.main()
