"""CODA controls without opening a physical device or requiring a checkpoint."""
import os
from pathlib import Path
import unittest
import torch
from coda_cases import material,SEED,sig,course,block
from coda_fit import (SEAL,STEPS,VALUE,FIELD,DeskRegion,new_region,count,build)


class Checks(unittest.TestCase):
    def test_parity_and_gradient(self):
        torch.manual_seed(SEED)
        p=DeskRegion().requires_grad_(False)
        net,opt=build(p,1)
        self.assertEqual(count(net)-sum(w.numel() for w in p.parameters()),19788)
        state=net.rest(5)
        z,obs=torch.randn(5,FIELD),torch.randn(5,2)
        hold,delta=torch.rand(*state.bank.shape[:2]),torch.randn_like(state.bank)
        x=z,hold,delta,obs,state
        a,m=p.update(*x)
        b,n=net.update(*x)
        self.assertTrue(torch.equal(a,b))
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(m,n,strict=True)))
        n.read.square().mean().backward()
        self.assertGreater(float(net.mix.weight.grad.norm()),0)
        self.assertEqual(float(net.phrase.weight.grad.norm()),0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        _,q=net.update(*x)
        q.read.square().mean().backward()
        self.assertGreater(float(net.phrase.weight.grad.norm()),0)
        self.assertTrue(torch.isfinite(q.read).all())
        self.assertFalse(any(w.grad is not None for w in p.parameters()))

    @unittest.skipUnless(os.environ.get("CIRCUIT_V2_HOME"),"local sealed alphabet")
    def test_course(self):
        tests,lessons,prior,stamp=material(Path(os.environ["CIRCUIT_V2_HOME"]))
        self.assertEqual(sig(stamp),SEAL)
        self.assertEqual(len(prior),24)
        for name,rows in tests.items():
            self.assertEqual(len(rows),24 if name=="held" else 12)
            for j,r in enumerate(rows):
                self.assertEqual(len({r["changed"],r["hero"],rows[j^1]["hero"]}),3)
                self.assertEqual(len({r["second"],r["item"],rows[j^1]["item"]}),3)
                self.assertNotIn(r["hero"],r["check"])
                self.assertNotIn(r["changed"],r["check"])
        diff=0
        for v,w in zip(lessons["paper"],lessons["shuffled"],strict=True):
            self.assertEqual(v[:-1],w[:-1])
            self.assertEqual(v[-1][1:],w[-1][1:])
            if v!=w:
                diff+=1
                self.assertTrue(v[-1][-1])
                self.assertEqual(v[0][2],v[-1][0])
                self.assertNotEqual(v[0][2],w[-1][0])
        self.assertEqual(diff,288)


if __name__=="__main__":
    unittest.main()
