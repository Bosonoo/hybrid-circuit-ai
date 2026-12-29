"""BARTER. Crossed experience, shared gradient and identity tests with no weights."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_cases as c
import barter_exam as e
import barter_intake as feed
import barter_teach as teach
from barter_teach import torch,nn


class Design(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(e.audit(),feed.STAMP)
        for i in (1,2,3):
            for j in (1,2,31,32,100,101,639,640):
                events=c.lesson(i,j)
                before=c.targets(events,"fork")
                swap=c.targets(events,"swap")
                self.assertEqual(c.targets(events,"random"),swap)
                self.assertEqual(c.targets(events,"aux"),before)
                self.assertEqual(c.targets(events,"serial"),before)
                self.assertEqual(swap==before,c.matched(i,j))
                for r,(x,y)in enumerate(zip(before,swap,strict=True)):
                    self.assertEqual(x[:7]+x[8:],y[:7]+y[8:])
                    self.assertEqual(x[7][0],y[7][0])
                    self.assertNotEqual(y[7][1],before[events[r]["donor"]][7][1])
                    self.assertEqual(x[7][1]==y[7][1],c.matched(i,j))

    def test_novel(self):
        stories=e.all_cases()
        self.assertEqual(len(stories),192)
        for r in stories:
            self.assertNotIn((r["n"],r["k"]),c.w.PRACTICE)
            self.assertNotIn(r["people"][0],c.w.PEOPLE)
            self.assertNotIn(r["item"],c.w.THINGS)
            self.assertEqual(set(r["answers"][-2:]),{str(r["n"]-r["k"]),str(r["n"]+r["k"])})
            for q in (0,1):
                self.assertEqual(r,e.partner(e.partner(r,q),q))
                self.assertNotEqual(e.partner(r,q)["n"],r["n"])

    def test_project(self):
        torch.manual_seed(41)
        u=teach.basis(1)
        x=torch.randn(8,640,requires_grad=True)
        y=torch.randn_like(x,requires_grad=True)
        self.assertTrue(torch.equal(x,teach.replace(x,x,u)))
        r=teach.replace(x,y,u)
        s=teach.replace(y,x,u)
        self.assertTrue(torch.allclose(x,teach.replace(r,s,u),atol=2.e-6,rtol=0))
        self.assertTrue(torch.allclose(r@u,y@u,atol=3.e-6))
        (r.square().mean()+s.mean()).backward()
        for value in (x,y):self.assertGreater(float(value.grad.norm()),0.)

    def test_independent_and_shared_gradient(self):
        a=torch.randn(4,6,requires_grad=True)
        step=teach.branches((a,(a*2,)))[1][0]
        self.assertEqual(step.shape,(32,6))
        step[9].sum().backward(retain_graph=True)
        self.assertTrue(torch.equal(a.grad[1],torch.full((6,),2.)))
        self.assertFalse(bool(a.grad[[0,2,3]].any()))
        a.grad=None
        step.sum().backward()
        self.assertTrue(torch.equal(a.grad,torch.full((4,6),16.)))

    def test_intervention_location_and_cleanup(self):
        class Slot(nn.Module):
            def forward(self,h,prev,reset):return h,prev,reset
        class Temp:
            layers=[None]*6+[Slot()]
        core=Temp()
        core.base=Temp()
        slot=core.base.layers[6]
        x=torch.ones(32,7,dtype=torch.long)
        x[::2,2]=2
        x[1::2,4]=2
        h=torch.randn(32,7,640,requires_grad=True)
        state=(torch.randn(32,640),)
        order=torch.tensor([22,23,30,31,6,7,14,15])
        h0=h.detach().clone()
        for arm in ("fork","aux","swap","random"):
            lab=teach.Tuition(1,arm)
            with teach.intervene(core,x,lab,order)as cache:
                out,prev,zero=slot(h,state,False)
            self.assertFalse(slot._forward_pre_hooks)
            self.assertIs(prev,state)
            self.assertFalse(zero)
            self.assertTrue(torch.equal(h,h0))
            m=out.ne(h).any(-1)
            target=x.eq(2)&((torch.arange(len(x))%8>=6)[:,None])
            self.assertTrue(torch.equal(m,target if arm in ("swap","random")else target&False))
            if arm=="swap":
                out.square().sum(dim=-1)[0:8].mean().backward()
                self.assertGreater(float(lab.U.grad.norm()),0.)
                self.assertGreater(float(h.grad[22].norm()),0.)
            if arm=="aux":self.assertEqual(cache["direction"].shape,(4,))
        with self.assertRaisesRegex(ValueError,"test"):
            with teach.intervene(core,x,lab,order):raise ValueError("test")
        self.assertFalse(slot._forward_pre_hooks)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
