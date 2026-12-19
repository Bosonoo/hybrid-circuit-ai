"""Isolation tests for speaker-sensitive plasticity."""
import unittest
import torch
from book_cell import make,count
from book_pledge import transplant,speakers


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1738)
        self.p=torch.tensor([[0,1,11,12,3,2,13,14,3,1,15,3,2,14,13,3],
                             [0,1,15,15,3,2,14,12,3,1,13,3,2,13,14,3]])

    def test_role(self):
        true=[0,1,1,1,0,0,0,0,0,1,1,0,0,0,0,0]
        lamps=speakers(self.p,torch.ones(2,1))
        self.assertEqual(lamps.tolist(),[true,true])
        for t in range(1,16):
            current=speakers(self.p[:,t:],lamps[:,t-1:t])
            self.assertTrue(torch.equal(current,lamps[:,t:]))

    def test_neutral(self):
        source=make(fast=False)
        target=make("pledge",fast=False)
        transplant(target,source)
        out,old=source(self.p)
        after,states=target(self.p)
        self.assertTrue(torch.equal(out,after))
        self.assertEqual(count(target)-count(source),274*256+8)
        for a,b in zip(old,states[:-1],strict=True):
            for x,y in zip(a,b,strict=True):
                self.assertTrue(torch.equal(x,y))
        self.assertEqual(sum(y.size(-1) for y in states[-1]),6145)
        after[:,-1,13].sum().backward()
        for p in (target.boost.weight,target.ports.weight):
            self.assertGreater(float(p.grad.norm()),0)
        for p in (target.read.weight,target.sensitivity.weight):
            self.assertEqual(float(p.grad.norm()),0)

    @torch.inference_mode()
    def test_no_carry_across_bos(self):
        net=make("pledge",fast=False)
        net.ports.weight.normal_(0,.01)
        net.boost.weight.normal_(0,.005)
        expected,last=net(self.p)
        _,before=net(self.p[:,:4])
        actual,end=net(self.p,before)
        self.assertTrue(torch.equal(expected,actual))
        for p,q in zip(last,end,strict=True):
            for a,b in zip(p,q,strict=True):
                self.assertTrue(torch.equal(a,b))
        current=None
        for a,b in ((0,4),(4,9),(9,12),(12,16)):
            out,current=net(self.p[:,a:b],current)
            torch.testing.assert_close(out,actual[:,a:b],atol=2.e-5,rtol=1.e-5)

    @torch.inference_mode()
    def test_isolated(self):
        net=make("pledge",fast=False)
        alt=make("echocharge",fast=False)
        alt.load_state_dict(net.state_dict())
        x=self.p
        a,s=net(x[:,:5])
        b,t=net(x[:,:5])
        self.assertTrue(torch.equal(a,b))
        for m in (net,alt):
            _,u=m(x[:,5:9],s)
            self.assertEqual(torch.equal(s[-1][0],u[-1][0]),m.locked)
            self.assertEqual(torch.equal(s[-1][1],u[-1][1]),m.locked)
            self.assertTrue((u[-1][0]>=0).all() and (u[-1][0]<=1).all() and (u[-1][1].abs()<=1).all())
        _,w=net(x[:,9:10],u)
        self.assertFalse(w[-1][0].any())
        self.assertTrue(torch.equal(w[-1][1],u[-1][1]))
        p=x.clone()
        p[:,6:]=23
        net.ports.weight.normal_(0,.01)
        net.boost.weight.normal_(0,.01)
        a,_=net(x)
        b,_=net(p)
        self.assertTrue(torch.equal(a[:,:6],b[:,:6]))

    def test_coupling(self):
        net=make("pledge",fast=False)
        with torch.no_grad():
            net.ports.weight.normal_(0,.01)
            net.boost.weight.normal_(0,.01)
        logits,_=net(self.p)
        logits[:,-1,13].sum().backward()
        self.assertGreater(net.read.weight.grad.abs().sum(),0)
        self.assertGreater(net.sensitivity.weight.grad.abs().sum(),0)
