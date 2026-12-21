"""MARGINALIA. Detect information leaks and reject a holdout fitted by mistake."""
from pathlib import Path
import unittest
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
from marginalia_cell import controls,project,levels,Select
from marginalia_measure import permutation,seal,fit
from inset_cell import Sheet,FEATURE,ROWS,DIGITS,Inset
from marginalia_run import compare


class Pins:
    def encode(self,z):
        a=torch.zeros(ROWS,FEATURE)
        b=torch.zeros(ROWS,DIGITS,dtype=torch.long)
        a[:len(z)]=1
        b[:len(z),0]=torch.as_tensor(z)+8
        return Sheet(a,b)


class Check(unittest.TestCase):
    def test_choice_no_light(self):
        torch.manual_seed(4)
        actor=Select(SimpleNamespace(decode=None),None,Pins(),Inset(),None)
        ordinary=torch.randn(12,4096)
        body=((torch.randn(12,64),),)
        packet=(ordinary,body,torch.zeros(12,ROWS,FEATURE))
        x=torch.zeros(12,7,dtype=torch.float64)
        x[::2,3]=1.
        w=[0.,0.,0.,1.,0.,0.,0.,-.5]
        calls=[]
        def visit(i):
            calls.append(i)
            return np.array([8],dtype=np.int16)
        volt,(text,state)=actor.choose(packet,x,w,visit)
        assert calls==list(range(0,12,2))
        assert torch.equal(text[1::2],ordinary[1::2])
        compare(state[:-1],body,torch.ones(12,dtype=torch.bool))
        def swapped(i):
            return np.array([2],dtype=np.int16)
        v,(t,s)=actor.choose(packet,x,w,swapped)
        assert torch.equal(volt,v) and torch.equal(t[1::2],text[1::2])
        compare(s,state,volt<=0.)
        assert not torch.equal(state[-1][0],s[-1][0])

    def test_first_piece(self):
        mask=torch.ones(4096,dtype=torch.bool)
        mask[:3]=False
        log=torch.zeros(5,4096)
        before=levels(log,mask)
        log[:,0]=90
        assert torch.equal(levels(log,mask),before)
        log[:,3]=22
        after=levels(log,mask)
        assert (after[:,2]>.99).all() and (after[:,-1]<before[:,-1]).all()

    def test_consequences(self):
        z=torch.zeros((32,7),dtype=torch.float64)
        z[::2,2]=1.
        benefit=z[:,2]
        methods=controls(z,benefit,list(reversed(range(len(z)))))
        signal=project(z,methods["learned"])
        assert torch.equal(signal>0.,benefit>0.)
        assert torch.equal(project(z,methods["shuffle"])>0.,benefit==0.)
        assert (project(z,methods["wording"])>0.).all()

    def test_grouping(self):
        batch=[dict(event="later",panel=panel) for panel in ("word","begin") for _ in range(24)]
        p=permutation(batch,1)
        assert all(j!=i and batch[j]==batch[i] for j,i in enumerate(p))
        with self.assertRaises(AssertionError):
            fit(batch*7,1)
        assert len(seal())==64


if __name__=="__main__":
    unittest.main()
