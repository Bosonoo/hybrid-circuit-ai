"""Curriculum integrity, counterfactual label and one-state checks."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import checkpoint as ck
import contract as io
import linger
import paper_window as w
import surface as s
from teach_words import prepare,printed
from word_contact import unpack
import word_world as env


class Phrases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=prepare("v2phase1/u000250.pt","cpu")
        cls.pad=w.Pad("cpu")

    def test_separation(self):
        env.validate()
        seen=set()
        for block in (env.TRAIN,env.HELD,env.HARD):
            for row in sum(block,()):
                for c in row:
                    self.assertIn(c,self.pad.charset)
                self.assertNotIn(row,seen)
                seen.add(row)

    @torch.no_grad()
    def test_label_swap(self):
        task=env.matched(201713,5,"cpu")
        before=s.start(self.net,task)
        before=before._replace(t=before.t+25)
        obs,e=linger.observe(task,before)
        altered=task._replace(role=(task.role+1)%4)
        hidden,other=linger.observe(altered,before)
        self.assertEqual(ck.differences(hidden,obs),0.)
        self.assertTrue((e.denied!=other.denied).any())
        self.assertEqual(ck.differences(self.net.tick(obs,before.live),
                                        self.net.tick(hidden,before.live)),0.)
        for a in obs:
            self.assertTrue(torch.equal(a,a.roll(5,0)))

    @torch.no_grad()
    def test_practice_screen(self):
        x=["Click it.","Click twice.","Do not click.","Drag the light."]
        page=env.sheet(self.pad,x,73221)
        state=w.initial(self.net,page)
        before=io.detach(state,True)
        end,tape=w.Loop(self.net,self.pad,page).run(page,state,env.FRAMES)
        q=printed(self.pad,tape)
        self.assertEqual(x,[a["heard"] for a in q])
        self.assertEqual([a["end"] for a in q],[1]*4)
        self.assertEqual(sum(a["keys"]+a["motion"]+a["buttons"] for a in q),0)
        self.assertEqual(ck.differences(before.live.charges.links,end.live.charges.links),0)
        t,_,_,ready,_=unpack(end.live.retina)
        self.assertTrue((ready==1.).all())
        self.assertTrue((t.norm(dim=1)>0).all())
        self.assertEqual(len(t.unique(dim=0)),4)
        task=env.matched(265321,1,"cpu")
        view=s.start(self.net,task,end)
        self.assertIs(view.live,end.live)
        self.assertIs(view.body,end.body)


if __name__=="__main__":
    unittest.main()
