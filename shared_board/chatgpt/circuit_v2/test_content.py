"""Checks on synthetic evidence, ordering, one-core integration and test layouts."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from content import write,M,START,END,Content
from fine import local
from fit_content import credit
import content_test
import poster_world
import duet_school as school


class Contact(unittest.TestCase):
    def test_selective_order(self):
        a,b,end=torch.eye(M)[:3,None]
        on=torch.ones(1,1)
        z=torch.zeros(1,2*M)
        ab=write(write(z,a,on),b,on)
        ba=write(write(z,b,on),a,on)
        self.assertTrue(torch.equal(ab[:,M:],ba[:,M:]))
        self.assertFalse(torch.equal(ab[:,:M],ba[:,:M]))
        self.assertTrue(torch.equal(write(ab,end,0.*on),ab))
        self.assertTrue(torch.equal(write(ab,end,on),write(ba,end,on)))
        self.assertEqual(END-START,2*M)
        self.assertLessEqual(END,24*90)

    def test_evidence_and_balance(self):
        words=torch.eye(4)[torch.tensor([[0,1],[0,2],[0,1],[0,2],[0,3]])]
        yes=torch.tensor([1,1,1,1,0],dtype=torch.bool)
        actions=torch.tensor([[1.,0.],[-1.,0.],[1.,0.],[-1.,0.]])[:,None]
        distinct,charge,counts=credit(words,yes,actions)
        scores=(distinct.T @ charge).tolist()
        self.assertEqual(scores,[0.,1.,1.,1.])
        self.assertEqual(counts["unobserved"],1)
        self.assertEqual(counts["directional"],2)
        _,constant,other=credit(words,yes,actions*0.)
        self.assertEqual(other["directional"],0)
        self.assertEqual(constant.sum(),1.)

    def test_continuity(self):
        d=torch.tensor([[0.,0.],[.1,.1],[1.5,0.],[0.,-1.5],[18.,0.]])
        a=local(d)
        self.assertTrue(torch.equal(a[0],d[0]))
        self.assertTrue(torch.equal(a[-1],d[-1]))
        self.assertAlmostEqual(float(a[2,0]),-float(a[3,1]))
        self.assertTrue(a[2,0]>1.9)
        t=torch.arange(0.,64.,.01)
        q=local(torch.stack((t,t*0.),1))
        self.assertTrue((q[1:,0]>q[:-1,0]).all())

    def test_unseen(self):
        content_test.check()
        for o in (13710331,13730339,13950389,13970391):
            prompts,pairs=poster_world.instructions(o,40)
            self.assertEqual(prompts[:40],prompts[40:80])
            self.assertEqual(pairs[:40],pairs[80:120])
            self.assertTrue(set(pairs).isdisjoint(school.pairs("seen")))
            for j in (0,1):
                self.assertEqual(sorted(p[j] for p in pairs[:40]),[k for k in range(8) for _ in range(5)])

    @torch.no_grad()
    def test_one_core(self):
        import checkpoint
        import paper_window as w
        for seed in (1,2,3):
            checkpoint.initialise(seed)
            model=Content(seed).eval()
            pad=w.Pad("cpu")
            view=pad.image(["Draw a square then a wave."]*2,9971+seed)
            stream=w.initial(model,view)
            obs=pad.observe(view,stream)[0]
            calls=[]
            h=model.core.register_forward_hook(lambda *args:calls.append(True))
            try:
                _,live,_=model.tick(obs,stream.live)
                self.assertEqual(len(calls),1)
                self.assertEqual(live.slow[0].numel(),24*90)
                self.assertEqual(live.charges.links[0].numel(),6144)
            finally:
                h.remove()


if __name__=="__main__":
    unittest.main()
