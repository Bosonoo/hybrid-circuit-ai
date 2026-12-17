"""Prove opposing labels and imagery, using practice-only scenes."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import checkpoint as ck
from colour import voltage,store
import colour_world as env
from colour_eval import Visit
import surface as ui
import linger


class Opposites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net,_=assembly.load("v2dye1/u000250.pt","cpu")
        cls.exam=Visit(cls.net,"cpu",n=2)

    @torch.no_grad()
    def test_labels(self):
        cards,text,sign,desired=env.pictures(self.exam.pad,1200211,2)
        self.assertTrue(all(torch.equal(x.frame[:2],x.frame[2:4]) for x in cards))
        self.assertTrue(torch.equal(sign[:2],-sign[2:4]))
        task=env.layout(1200211,2,desired,"base")
        s=ui.start(self.net,task)
        st=s._replace(t=s.t+24)
        a,e=linger.observe(task,st)
        swapped=task._replace(screen=task.screen._replace(target=task.screen.target.flip(1)))
        b,other=linger.observe(swapped,st)
        self.assertEqual(ck.differences(a,b),0.)
        self.assertTrue(torch.all((e.centre-other.centre).norm(dim=1)>35.))
        self.assertEqual(ck.differences(self.net.tick(a,st.live),self.net.tick(b,st.live)),0.)

    @torch.no_grad()
    def test_consumption(self):
        cards,_,sign,_=env.pictures(self.exam.pad,1200211,2)
        prior=self.net.initial(8)
        from word_contact import BASE,D
        state=prior.retina.activity.clone()
        state[:,BASE:BASE+D]=.25
        state[:,-2]=1.
        active=prior._replace(retina=prior.retina._replace(activity=state))
        import contract as io
        obs=env.teach(io.rest(torch.full((8,2),60.)),sign)
        _,after,_=self.net.tick(obs,active)
        _,twice,_=self.net.tick(obs,after)
        self.assertEqual(ck.differences(voltage(after),voltage(twice)),0.)
        self.assertTrue(torch.equal(voltage(after),.25*sign[:,None].expand(-1,D)))
        blocked=obs._replace(fresh=~obs.fresh)
        _,left,_=self.net.tick(blocked,active)
        self.assertEqual(ck.differences(voltage(left),voltage(prior)),0.)
        self.assertTrue(torch.equal(store(after,voltage(prior)).slow,prior.slow))

    @torch.no_grad()
    def test_score_dimensions(self):
        r=self.exam.run(1200211,"base")
        self.assertEqual(r["summary"]["n"],8)
        self.assertEqual(r["ticks"],298)
        self.assertEqual(len(r["rows"]),8)
        self.assertEqual(r["summary"]["groups"]["single"]["pairs"]["n"],2)


if __name__=="__main__":
    unittest.main()
