"""Small deterministic checks of the ordered link path and direct light meter."""
import unittest
import torch

from book_cell import make,count
from book_rivet import transplant
from book_reply import Reader
from roomlight import Fixed,Meter
from book_pad import Pad


class CircuitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9375)

    def test_attachment_and_count(self):
        for size in ("small","medium"):
            old=make("rail",size,False)
            x=torch.randint(8,4096,(2,37))
            x[:,:2]=torch.tensor([0,1])
            x[:,18:20]=torch.tensor([3,2])
            ref,prior=old(x)
            for kind in ("rivet","drain"):
                m=make(kind,size,False)
                transplant(m,old)
                y,state=m(x)
                self.assertEqual(count(m)-count(old),98*m.d+32)
                self.assertEqual(state[-1][0].shape,(2,6144))
                self.assertTrue(torch.equal(y,ref))
                for a,b in zip(state[:-1],prior,strict=True):
                    self.assertTrue(all(torch.equal(v,z) for v,z in zip(a,b)))
                self.assertTrue(torch.equal(state[-1][1],torch.zeros(2,1)))
                self.assertLessEqual(state[-1][0].abs().max(),1.)
                self.assertEqual(bool(state[-1][0].count_nonzero()),kind=="rivet")

    def test_cut_and_boundary(self):
        m=make("rivet","small",False)
        torch.nn.init.normal_(m.couple.weight,std=.05)
        x=torch.randint(8,4096,(3,57))
        x[:,:2]=torch.tensor([0,1])
        x[:,26:28]=torch.tensor([3,2])
        x[:,37:39]=torch.tensor([0,1])
        y,tail=m(x)
        lead,a=m(x[:,:11])
        mid,b=m(x[:,11:33],a)
        rem,c=m(x[:,33:],b)
        end,_=m(x[:,37:])
        torch.testing.assert_close(torch.cat([lead,mid,rem],1),y,rtol=4.e-5,atol=2.e-5)
        torch.testing.assert_close(end,y[:,37:],rtol=4.e-5,atol=2.e-5)
        torch.testing.assert_close(c[-1][0],tail[-1][0],rtol=4.e-5,atol=2.e-5)
        _,fresh=m(x[:,:26])
        self.assertTrue(torch.equal(fresh[-1][0],b[-1][0]))
        loss=y[:,15:35].square().mean()
        loss.backward()
        for p in (m.rate.weight,m.contacts.weight,m.address.weight,m.couple.weight,m.embedding.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(float(p.grad.abs().max()),0.)

    def test_stability_and_disconnection(self):
        m=make("rivet","small",False)
        torch.nn.init.normal_(m.couple.weight,std=.04)
        a=torch.tensor([[0,1]+[51,807,615,82,761,328,87]*20])
        _,live=m(a)
        prior=live[:-1]+((torch.zeros_like(live[-1][0]),live[-1][1]),)
        q=torch.tensor([[3,2,82]])
        y,held=m(q,live)
        z,erased=m(q,prior)
        self.assertTrue(torch.equal(live[-1][0],held[-1][0]))
        self.assertGreater(float((y-z).detach().abs().max()),1.e-4)
        self.assertFalse(erased[-1][0].any())
        self.assertLessEqual(held[-1][0].abs().max(),1.)
        off=make("drain","small",False)
        off.load_state_dict(m.state_dict())
        a,_=off(q,live)
        b,_=off(q,prior)
        self.assertTrue(torch.equal(a,b))

    def test_meter(self):
        old=Pad(fast=False)
        torch.nn.init.normal_(old.lamps.weight,std=.1)
        m=Fixed(fast=False)
        m.load_state_dict(old.state_dict())
        prompt=torch.tensor([[0,1,9,20,92,3,2],[0,1,59,14,80,3,2]])
        y,_=m(prompt)
        self.assertTrue(torch.equal(y,old(prompt)[0]))
        m.view=3
        z,_=m(prompt)
        self.assertTrue(torch.equal(y[:,:-1],z[:,:-1]))
        self.assertFalse(torch.equal(y[:,-1],z[:,-1]))
        reader=Meter.__new__(Meter)
        reader.device="cpu"
        reader.net=m
        reader.seed=2
        reader.decode=lambda v:v
        results,state=reader.generate(prompt.tolist(),limit=8)
        raw,tail=Reader.generate(reader,prompt.tolist(),limit=8)
        self.assertEqual([{k:v for k,v in x.items() if k!="contact"} for x in results],raw)
        self.assertTrue(all(torch.equal(v,w) for a,b in zip(state,tail) for v,w in zip(a,b)))
