"""Unit-level optical and chronological contracts, no checkpoints or GPU."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import unittest
import torch
from afterimage import adjust,delayed
from fit_age import fit_peak
from ground import effect,adapted
import order_world
from series_order import K,charge,accumulate,END,STOP,ROWS,SIZE
from surface_light import middle


class Exposure(unittest.TestCase):
    def test_fresh_and_aged(self):
        age=torch.tensor([0.,.08,.10,.13,.35,.5])
        fresh=torch.tensor([False,False,False,False,False,True])
        gain=delayed(age,fresh)
        self.assertTrue(torch.allclose(gain,torch.tensor([0.,0.,.5,1.,1.,0.])))
        drives=torch.linspace(.05,.95,30).reshape(-1,5)
        actual=adjust(drives,gain,-3.)
        self.assertTrue(torch.equal(actual[:,:4],drives[:,:4]))
        self.assertTrue(torch.equal(actual[gain==0.],drives[gain==0.]))
        self.assertTrue((actual[gain>0.,4]<drives[gain>0.,4]).all())
        self.assertTrue(torch.equal(drives,adjust(drives,gain,0.)))

    def test_calibrate_no_boost(self):
        sample=torch.zeros((4,3,7))
        sample[:,:,0]=.5
        sample[:,:,5]=1.
        sample[:,:,6]=.2
        sample[:,0,0]=.9
        sample[:,0,5]=0.
        w,totals=fit_peak(sample)
        self.assertEqual(w,-4.)
        self.assertEqual(totals["eligible"],8)
        sample[:,:,0]=.001
        self.assertEqual(fit_peak(sample)[0],0.)
        sample[:,:,5]=0.
        with self.assertRaises(AssertionError):
            fit_peak(sample)

    def test_ink_needs_visible_matching_sample(self):
        view=torch.full((3,3,128,128),.87)
        colour=torch.tensor([.25,.11,.72])
        view[:,:,2:4,104:124]=1.
        view[:,:,14:16,104:124]=0.
        view[:,:,6:12,108:120]=colour[:,None,None]
        view[:,:,32:44,22:35]=colour[:,None,None]
        view[2,:,2:4,104:124]=0.
        goals=colour.expand(3,3).clone()
        goals[1]=1.-goals[1]
        saved=view.clone()
        patch=effect(view,goals)
        self.assertTrue(torch.equal(saved,view))
        self.assertEqual(float(patch[1:].abs().max()),0.)
        self.assertEqual(float(patch[:,:16].abs().max()),0.)
        self.assertTrue((patch[0,32:44,22:35]>.6).all())
        moved=adapted(view,patch,1.)
        self.assertTrue(torch.equal(moved[:,[0,2]],view[:,[0,2]]))
        self.assertTrue(torch.equal(moved[:,:,0:16],view[:,:,0:16]))
        self.assertTrue(torch.equal(adapted(view,patch,0.),view))
        self.assertTrue(torch.equal(saved,view))
        self.assertEqual(tuple(middle(view).shape),(3,31))


class Order(unittest.TestCase):
    def test_hold_and_punctuation(self):
        self.assertLessEqual(END,ROWS*SIZE)
        self.assertEqual(END-STOP,2*K)
        trace=torch.zeros(1,2*K)
        one=torch.ones((1,1),dtype=torch.bool)
        pulse=torch.ones(1,K)
        held=charge(trace,pulse,one,~one,~one)
        self.assertTrue(torch.equal(held,trace))
        for c,value in zip("ab cx.",[1.,.2,.1,.9,.2,.5],strict=True):
            previous=one if c in "b x." else ~one
            trace=charge(trace,pulse*value,one if c.isalpha() else ~one,previous,one,accumulate)
        self.assertTrue(torch.allclose(trace[:,:K],pulse*.029))
        self.assertTrue(torch.allclose(trace[:,K:],pulse*.018))

    def test_chronology(self):
        one=torch.ones((2,1),dtype=torch.bool)
        pulse=torch.eye(K)[:2]
        def run(*step):
            trace=torch.zeros(2,2*K)
            for x in (pulse,pulse.flip(0)):
                trace=charge(trace,x,~one,~one,one,*step)
            return torch.equal(trace[0],trace[1])
        self.assertTrue(run(accumulate))
        self.assertFalse(run())

    def test_boundary_update(self):
        from word_clock import change
        pair=torch.zeros(2,2*K)
        first=torch.eye(K)[[0,1]]
        last=torch.eye(K)[[2,3]]
        punctuation=torch.eye(K)[[4,4]]
        one=torch.ones((2,1),dtype=torch.bool)
        self.assertTrue(torch.equal(change(pair,first,punctuation,one,~one),pair))
        state=change(pair,first,punctuation,one,one)
        self.assertFalse(torch.equal(state[0,:K],state[1,:K]))
        self.assertTrue(torch.equal(state[0,K:],state[1,K:]))
        after=change(state,last,punctuation,one,one)
        swapped=change(state,last.flip(0),punctuation,one,one)
        self.assertTrue(torch.equal(after[:,K:],swapped[:,K:]))
        self.assertFalse(torch.equal(after[:,:K],swapped[:,:K]))
        self.assertFalse(torch.equal(after[0,K:],after[1,K:]))
        suffix=change(after,last,punctuation,~one,one)
        self.assertFalse(torch.equal(after[:,K:],suffix[:,K:]))

    def test_order_sets(self):
        observed=set()
        for split in order_world.ORIGINS:
            pairs,labels=order_world.pairs(split)
            self.assertEqual(len(pairs),1024)
            self.assertEqual(labels.count("permuted"),640)
            self.assertEqual(set(labels),set(order_world.CASES))
            for (_,_,name,yes,no),kind in zip(pairs,labels,strict=True):
                self.assertNotIn(name,observed)
                observed.add(name)
                if kind=="permuted":
                    self.assertEqual(sorted(yes.lower().split()),sorted(no.lower().split()))
                    self.assertEqual(yes.split()[-1],no.split()[-1])
                self.assertLessEqual(max(len(yes),len(no)),47)


if __name__=="__main__":
    unittest.main()
