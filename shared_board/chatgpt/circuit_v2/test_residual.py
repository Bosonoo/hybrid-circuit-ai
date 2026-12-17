"""Practice-only invariants for opposite pairs and the slow update."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import assembly
import checkpoint as ck
import colour_life as c
from colour import voltage
import colour_world as env
import contract as io
import linger
from residual import advance
import surface as ui
from word_contact import BASE,D


class Change(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net,_=assembly.load("v2delta1/u000250.pt","cpu")
        cls.pad=c.w.Pad("cpu")

    def test_labels_balanced(self):
        (a,b),cards,labels=c.curriculum(1200271,4)
        self.assertEqual(len(set(a+b+sum(cards,[]))),34*4)
        self.assertTrue((labels.sum(0)==0.).all())
        self.assertTrue(np.all(np.abs(labels)==1.))

    def test_update(self):
        x=torch.eye(2)
        w=advance(x,torch.ones((2,1)),x)
        self.assertTrue(torch.equal(x,w))
        self.assertTrue(torch.equal(-x,advance(x,-torch.ones((2,1)),x)))
        old=torch.tensor([[.4,.5,-.8],[1.,-1.,.5]])
        self.assertTrue(torch.equal(old,advance(old,torch.zeros((2,1)),old)))
        self.assertTrue(torch.equal(old,advance(old,torch.ones((2,1)),0.*old)))
        self.assertTrue(torch.isfinite(advance(old,torch.ones((2,1)),0.*old)).all())

    @torch.no_grad()
    def test_blind(self):
        before=c.question(self.pad,1200271,False,2)
        after=c.question(self.pad,1200271,True,2)
        self.assertEqual(ck.differences(before[0],after[0]),0.)
        self.assertTrue(torch.equal(before[-1][:4],-after[-1][:4]))
        self.assertTrue(torch.equal(before[-1][4:],after[-1][4:]))
        state=ui.start(self.net,before[2])
        state=state._replace(t=state.t+20)
        a,x=linger.observe(before[2],state)
        b,y=linger.observe(after[2],state)
        self.assertTrue((x.centre[:4]!=y.centre[:4]).any(1).all())
        self.assertEqual(ck.differences(a,b),0.)
        self.assertEqual(ck.differences(self.net.tick(a,state.live),self.net.tick(b,state.live)),0.)

    @torch.no_grad()
    def test_reversal(self):
        def expose(st):
            activity=st.retina.activity.clone()
            activity[:,BASE:BASE+D]=.25
            activity[:,-2]=1.
            return st._replace(retina=st.retina._replace(activity=activity))
        body=io.rest(torch.full((8,2),60.))
        light=env.teach(body,torch.ones(8))
        other=env.teach(body,-torch.ones(8))
        _,one,_=self.net.tick(light,expose(self.net.initial(8)))
        _,two,_=self.net.tick(other,expose(one))
        self.assertTrue(torch.equal(voltage(two),-voltage(one)))
        self.assertFalse(torch.equal(voltage(one),voltage(two)))
        for obs in (other._replace(fresh=~light.fresh),env.teach(body,torch.zeros(8))):
            _,old,_=self.net.tick(obs,expose(one))
            self.assertTrue(torch.equal(voltage(one),voltage(old)))
        self.assertTrue(torch.equal(one.slow.flatten(1)[:,D:],two.slow.flatten(1)[:,D:]))


if __name__=="__main__":
    unittest.main()
