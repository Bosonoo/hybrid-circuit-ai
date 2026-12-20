"""Numerical equivalence, branch isolation and permission independence."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarters_cases import ROUTES,held,lessons
from quarters_cell import Quarters,Refrain,permission
from galley_run import state_distance


class CheckQuarters(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(36)
        cls.base=Refrain("small",False,1).eval().requires_grad_(False)
        # Exercise a non-neutral panel in the synthetic fixture.
        cls.base.intensity.weight.normal_(0.,.04)
        cls.base.spread.weight.normal_(0.,.01)
        cls.base.couple.weight.normal_(0.,.02)
        cls.x=torch.tensor([[0,1,10,23,52,3,2,15,3,1,634,567,12,3,2,24],
                            [0,1,54,18,3,2,25,3,1,18,547,19,23,3,2,15]])

    @torch.no_grad()
    def test_same_at_start(self):
        base=self.base
        ref,state=base(self.x)
        for route in ROUTES:
            q=Quarters(base,route)
            y,s=q(self.x)
            self.assertTrue(torch.equal(ref,y))
            self.assertEqual(state_distance(s,state),0.)
            self.assertEqual(sum(t.numel() for t in s[-2])//2,6145)
            for a,b in zip(s[-1],state[-1]):
                self.assertTrue(torch.equal(a,b))

    def test_independent(self):
        a=torch.tensor([[-1.,0.,0.,0.]],requires_grad=True)
        for route,want in zip(ROUTES,([0]*4,[1]*4,[1,0,0,0],[1,1,0,0])):
            m=permission(a,route)
            self.assertEqual((m<1).to(torch.long).tolist(),[want])
            self.assertTrue(torch.all((0<=m)&(m<=1)))
        self.assertTrue(torch.equal(permission(a,"near",True),permission(a,"four")))
        edge=torch.zeros_like(a,requires_grad=True)
        permission(edge,"four").sum().backward()
        self.assertTrue(torch.equal(edge.grad,torch.full_like(a,.5)))

    def test_unchanged_rolling_bank(self):
        q=Quarters(self.base,"near")
        _,ref=self.base(self.x)
        with torch.no_grad():
            q.bank.enable.weight.normal_()
            _,s=q(self.x)
        self.assertTrue(torch.equal(s[-1][0],ref[-1][0]))
        self.assertFalse(torch.equal(s[-2][0],ref[-2][0]))
        _,later=q(torch.tensor([[2,10,15,86,3]]*2),s)
        self.assertTrue(torch.equal(later[-2][0],s[-2][0]))

    def test_prefix_and_gradient(self):
        q=Quarters(self.base,"near")
        prev=q.initial(2)
        _,prev=q(self.x[:,:6],prev)
        prev=tuple(tuple(v.detach() for v in pair) for pair in prev)
        v=self.x[:,6:]
        full,end=q(v,prev)
        shared,bank=q.suffix(q.prefix(v,prev))
        self.assertTrue(torch.equal(full,shared))
        self.assertTrue(torch.equal(end[-2][0],bank[0]))
        p=list(q.bank.parameters())
        g=torch.autograd.grad(full.square().mean(),p)
        h=torch.autograd.grad(shared.square().mean(),p)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(g,h)))
        self.assertGreater(h[-1].abs().sum(),0.)

    def test_histories(self):
        deck=list(held())
        self.assertEqual(len(deck),192)
        self.assertEqual(len({d["before"][0] for d in deck}),48)
        for j in range(0,192,4):
            change,discuss,imagine,other=deck[j:j+4]
            self.assertEqual(change["before"],other["before"])
            self.assertNotEqual(change["ask"],other["ask"])
            self.assertEqual(change["ask"],discuss["ask"])
            self.assertNotEqual(change["truth"],discuss["truth"])
            self.assertEqual(imagine["truth"],discuss["truth"])
            self.assertEqual(other["truth"],other["old"])
        self.assertFalse(set(d["truth"] for d in deck)&set(d["truth"] for d in lessons(1)))


if __name__=="__main__":
    unittest.main()
