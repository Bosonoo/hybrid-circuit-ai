import torch
import unittest
from collections import Counter
from invite_cases import exercise,deck,assigned,HELD,SIZE,freeze
from invite_fit import order,LOCK
from invite_cell import Lights,Invitation,adjust,through,TAGS,LENGTH


class InvitationTest(unittest.TestCase):
    def test_matched(self):
        self.assertEqual(freeze()[2],LOCK)
        self.assertEqual(len(deck()),96)
        self.assertEqual(Counter(v for row in exercise() for v in row),Counter(
              {(j,q):4 for j in range(96) for q in (0,1)}))
        self.assertEqual(Counter(k for j in range(SIZE) for k in assigned(j)),
                         Counter({k:4 for k in range(len(HELD))}))

    def test_schedule(self):
        for i in (1,2,3):
            items=order(i)
            self.assertEqual(items.shape,(768,64))
            self.assertEqual(int(items.min()),0)
            self.assertLess(int(items.max()),48*41)
            c=items.remainder(41)
            lesson=(c>=2)&(c<34)
            self.assertTrue(lesson[:,:32].all())
            self.assertFalse(lesson[:,32:].any())
            self.assertTrue(torch.equal(items[:,:32:2]+1,items[:,1:32:2]))

    def test_neutral_start(self):
        menu=torch.randn(11,4).softmax(-1)
        tags=torch.randn(11,TAGS)
        x=torch.randint(1,4096,(11,LENGTH))
        m=Invitation()
        actual,scope,live=m(Lights(menu,tags,x))
        self.assertTrue(torch.equal(menu,actual))
        (live.square().sum()+scope.sum()).backward()
        self.assertGreater(float(m.events.weight.grad.norm()),0.)

    def test_charge(self):
        g=torch.Generator().manual_seed(555)
        q=torch.rand(5,16,7,generator=g)
        v=torch.randn(5,16,7,generator=g)
        state=torch.zeros(5,7)
        for t in range(16):
            state=q[:,t]*state+v[:,t]
        self.assertTrue(torch.allclose(state,through(q,v),atol=2.e-6))
        self.assertTrue(torch.allclose(state,through(
            torch.cat((q,torch.ones_like(q)),1),torch.cat((v,torch.zeros_like(v)),1)),atol=2.e-6))

    def test_no_write_gain_or_change_of_ratio(self):
        menu=torch.randn(512,4).softmax(-1)
        s=adjust(menu,10*torch.randn(512),10*torch.randn(512))
        self.assertTrue(torch.equal(menu[:,0],s[:,0]))
        self.assertTrue(torch.allclose(s.sum(1),torch.ones(512),atol=1.e-6))
        self.assertTrue(bool((s>=0).all()))
        self.assertLess(float((s[:,1]*menu[:,3]-s[:,3]*menu[:,1]).abs().max()),1.e-6)
        old=torch.tensor([[0.,0.,1.,0.]])
        self.assertTrue(torch.equal(adjust(old,torch.tensor([80.]),torch.tensor([80.])),old))


if __name__=="__main__":
    unittest.main()
