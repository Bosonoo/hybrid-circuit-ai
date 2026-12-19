"""Training preconditions for fixed orthographic contacts and their control."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from book_affix import PAIRS,wiring
from book_cell import VOCAB,make,count
from book_pin import transplant


class AffixTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(133)
        torch.set_num_threads(1)

    def test_pairs(self):
        ids=torch.arange(VOCAB)
        true,false=wiring(True),wiring(False)
        self.assertEqual(int((true!=false).sum()),846)
        self.assertTrue(torch.equal(true!=ids,false!=ids))
        self.assertTrue(torch.equal(true[true],ids))
        self.assertTrue(torch.equal(false[false],ids))
        self.assertTrue(torch.equal(false[:8],ids[:8]))

    def test_first_transfer(self):
        base=make("rail",fast=False)
        seq=torch.tensor([[0,1,264,91,3,2,158,80,117,3,0]])
        old,prior=base(seq)
        before=None
        for kind in ("pin","affix","misfold"):
            torch.manual_seed(1957)
            net=make(kind,fast=False)
            transplant(net,base)
            if before is not None:
                self.assertEqual(count(before),count(net))
                for a,b in zip(before.parameters(),net.parameters(),strict=True):
                    self.assertTrue(torch.equal(a,b))
            before=net
            pred,new=net(seq)
            self.assertTrue(torch.equal(pred,old))
            for u,v in zip(prior,new[:-1],strict=True):
                for a,b in zip(u,v,strict=True):
                    self.assertTrue(torch.equal(a,b))

    def test_voltage(self):
        for kind in ("affix","misfold"):
            net=make(kind,fast=False)
            ids=torch.arange(VOCAB)
            stim=net.embedding(ids)*math.sqrt(net.d)
            a=net.source(stim,ids)
            self.assertTrue(torch.equal(a,a[net.crossed]))
            self.assertTrue(torch.equal(a[:8],stim[:8]))
            self.assertEqual(torch.equal(a[264],a[91]),kind=="affix")
            self.assertTrue(torch.isfinite(a).all())

    def test_chunk_and_control(self):
        for kind in ("affix","misfold"):
            net=make(kind,fast=False)
            torch.nn.init.normal_(net.enable.weight,std=.04)
            x=torch.randint(8,VOCAB,(2,29))
            x[:,14]=0
            x[:,15]=264
            y,state=net(x)
            a,m=net(x[:,:9])
            b,n=net(x[:,9:],m)
            c,isolated=net(x[:,14:])
            torch.testing.assert_close(torch.cat((a,b),1),y,atol=2e-5,rtol=1e-4)
            torch.testing.assert_close(c,y[:,14:],atol=2e-5,rtol=1e-4)
            for s in (n,isolated):
                for row,group in zip(s,state,strict=True):
                    for u,v in zip(row,group,strict=True):
                        torch.testing.assert_close(u,v,atol=2e-5,rtol=1e-4)
            self.assertLessEqual(float(state[-1][0].detach().abs().max()),1.)
            y.square().mean().backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0)
            self.assertGreater(float(net.embedding.weight.grad[net.crossed[264]].abs().sum()),0.)


if __name__=="__main__":
    unittest.main()
