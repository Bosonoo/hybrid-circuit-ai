"""EARMARK. Clock order, initial parity, return and control isolation."""
from pathlib import Path
import unittest
import numpy as np
import torch
from earmark_fit import start,LOCK
from earmark_cell import Memory,transmission,coded
from earmark_cases import deck,sig,order,BATCH,UPDATES,N,GROUP
from earmark_tape import terminal
from surpriser_cell import Competition


class Handoff(unittest.TestCase):
    def test_deck(self):
        root=Path.home()/"Documents"/"data"/"hybrid-circuit-v2"
        if not (root/"v2books/edition1/alphabet.json").exists():
            self.skipTest("requires the local vocabulary")
        cases,held,seal=deck(root)
        self.assertEqual(sig(seal),LOCK)
        self.assertEqual(len(cases),6*N)
        self.assertEqual(len(held),16)

    def test_balanced(self):
        for i in (1,2,3):
            plan=order(i)
            self.assertEqual(plan.shape,(UPDATES,BATCH))
            self.assertTrue(np.all(plan[:,:4*GROUP].reshape(-1,4)%4==np.arange(4)))
            self.assertTrue(np.all(np.bincount(plan.flatten())==UPDATES*GROUP//N))

    def test_state(self):
        field,_=start(1)
        change=Competition()
        x=torch.randn(4,96)
        self.assertEqual(float((coded(x)-coded(x+5.)).abs().max())<1.e-5,True)
        prior,_=change.at(x)
        post=torch.roll(prior,1,-1)
        data=Memory(torch.zeros(4,32,192),torch.ones(4,12,16),torch.zeros(4),
                 torch.tensor([1,0,2,4]),x)
        old=((torch.ones(4),),tuple(data)+(post,))
        fresh=((torch.zeros(4),),tuple(data)+(prior,))
        answer=transmission(old,fresh,change,field,True)
        self.assertTrue(torch.equal(answer[-1][1],fresh[-1][1]))
        with torch.no_grad():
            field.shift.weight.normal_(std=.2)
        answer=transmission(old,fresh,change,field,True)
        control=transmission(old,fresh,change,field,False)
        base=old[:-1]+(old[-1][:-1]+(prior,),)
        self.assertTrue(torch.equal(transmission(base,fresh,change,field,False)[-1][1],control[-1][1]))
        self.assertIs(transmission(None,fresh,change,field,True),fresh)
        self.assertFalse(torch.equal(answer[-1][1],control[-1][1]))
        self.assertTrue(torch.equal(answer[-1][1][1],fresh[-1][1][1]))
        self.assertIs(answer[0],fresh[0])
        for j,v in enumerate(fresh[-1]):
            if j!=1:
                self.assertIs(answer[-1][j],v)

    def test_final_stop(self):
        torch.manual_seed(42)
        c=Competition()
        with torch.no_grad():
            c.bend.weight.normal_(std=.06)
        z=torch.randn(3,96)
        base=torch.randn(3,12,16)
        codes=torch.zeros(3,12,dtype=torch.long)
        codes[0,0]=3
        codes[1,:2]=torch.tensor([17,3])
        codes[2,:]=torch.tensor([65]*11+[3])
        p,q=terminal(c,base,z,codes)
        _,adjust=c.at(z)
        strength=p
        for j in range(12):
            u=c.step(p,base[:,:,None]+adjust,strength,codes[:,j],j+1,True)
            strength=torch.where(codes[:,j:j+1].ne(0),u,strength)
        torch.testing.assert_close(q,strength,atol=.0001,rtol=1e-5)


if __name__=="__main__":
    unittest.main()
