"""Check the temporal evidence path without running any fitting job."""
import unittest
import torch
from torch.nn import functional as F
import trail_memory as z
import thread_memory as t
import thread_test as trial
from collections import namedtuple


class TraceTest(unittest.TestCase):
    def test_clock(self):
        code=z.codebook(3)
        assert torch.equal(code,z.codebook(3))
        self.assertFalse(torch.equal(code,z.codebook(1)))
        x=torch.arange(65)[None]
        empty=torch.zeros(1,z.FEATURES)
        out=z.charge(empty,x,code)
        old=empty
        on=torch.ones(1,dtype=torch.bool)
        for j,k in enumerate(x[0]):
            q=z.propagate(old,F.one_hot(k[None],65).float() @ code,on)
            self.assertTrue(torch.equal(q,out[:,j]))
            self.assertTrue(torch.equal(q,z.propagate(q,code[2:3],~on)))
            old=q
        first=out[0,0].view(z.CELLS,-1)
        self.assertTrue(torch.allclose(first[0],code[0]*(1.-z.KEEP)))
        self.assertFalse(first[1:].any())
        self.assertTrue(out.abs().max()<=code.abs().max()+1.e-6)
        after=z.charge(out[:,9],x[:,10:],code)
        self.assertTrue(torch.equal(after,out[:,10:]))

    def test_line_isolation(self):
        code=z.codebook(2)
        x=torch.tensor([[2,4,0,23,6],[8,12,0,23,6]])
        state=torch.zeros(2,z.FEATURES)
        a=z.charge(state,x,code,True)
        b=z.charge(state,x,code)
        self.assertFalse(torch.equal(b[0,-1],b[1,-1]))
        self.assertTrue(torch.equal(a[:,:2],b[:,:2]))
        self.assertFalse(a[:,2].any())
        self.assertTrue(torch.equal(a[:,3:],z.charge(state,x[:,3:],code,True)))
        self.assertTrue(torch.equal(a[0,-1],a[1,-1]))
        hold=z.propagate(a[:,-1],code[0:1].expand(2,-1),torch.tensor([False,True]),torch.ones(2))
        self.assertTrue(torch.equal(hold[0],a[0,-1]))
        self.assertFalse(hold[1].any())

    def test_swap_changes_only_spelling(self):
        key=torch.arange(2*(z.CUT+z.FEATURES)).view(2,-1).float()
        fake=namedtuple("Pair",["lkey"])(key)
        got=trial.exchange(fake)
        self.assertTrue(torch.equal(trial.remembered(got),trial.remembered(fake).roll(-1,0)))
        self.assertTrue(torch.equal(got.lkey[:,:t.PREVIOUS],key[:,:t.PREVIOUS]))
        self.assertTrue(torch.equal(got.lkey[:,t.PREVIOUS+t.CONTACTS:],key[:,t.PREVIOUS+t.CONTACTS:]))
        self.assertTrue(torch.equal(trial.exchange(got).lkey,key))

    def test_delayed_and_cut(self):
        code=z.codebook(1)
        a=torch.zeros(1,z.FEATURES)
        x=torch.tensor([[7,6,7,6,7],[6,7,7,6,7]])
        trace=z.charge(a.expand(2,-1),x,code)
        self.assertFalse(torch.equal(trace[0,-1],trace[1,-1]))
        y=x.clone()
        y[:,-1]=22
        self.assertTrue(torch.equal(trace[:,:-1],z.charge(a.expand(2,-1),y,code)[:,:-1]))

    def test_signal_gradient(self):
        code=z.codebook(1).requires_grad_()
        x=torch.arange(48)[None]
        z.charge(torch.zeros(1,z.FEATURES),x,code)[:,-1].square().mean().backward()
        self.assertGreater(float(code.grad[28].abs().max()),0)
        self.assertEqual(float(code.grad[48:].abs().max()),0)


if __name__=="__main__":
    unittest.main()
