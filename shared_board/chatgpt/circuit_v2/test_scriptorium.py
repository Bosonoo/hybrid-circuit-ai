"""SCRIPTORIUM. Isolate the decaying physical current, supervised contrasts and controls."""
from pathlib import Path
import math
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cell import Pen,intervene
from scriptorium_cases import lock,PANEL,blocked,old,prompts,questions,cases,EXTRA
from scriptorium_fit import paired,SEAL,piece,deck
from scriptorium_lessons import POSITIONS,THINGS


class Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(36)
        self.tokens=torch.tensor([[0,1,20,21,3,2,34,22,3,1,8,3,2,41,3,0,1,37,3,2,32]])
        self.net=Pen(32,"early",False)
        self.v=torch.randn(1,self.tokens.shape[1],32)

    def test_transfer(self):
        self.assertEqual(lock(),SEAL)
        self.assertEqual(len(set(sum(EXTRA,()))),24)
        self.assertFalse(set(sum(EXTRA,()))&set(POSITIONS+THINGS))
        for k in PANEL:
            self.assertEqual(len(set(prompts(k))),4 if k in ("return","carry") else 12)
            self.assertEqual(len(cases(k)),12)
            self.assertEqual(len(questions(k)),3)
        self.assertTrue(blocked())

    def test_course_inputs(self):
        x=torch.randint(8,4096,(deck.BATCH,257))
        a,b=piece(x,1)
        c,d=piece(x|deck.GOLD|deck.ANSWER,1)
        self.assertTrue(torch.equal(a,c))
        self.assertFalse(torch.equal(b,d))

    def test_contacts(self):
        s=self.net.initial(1)
        expected=0
        for j,word in enumerate(self.tokens[0].tolist()):
            before=s[0]
            _,s=self.net(self.v[:,j:j+1],self.tokens[:,j:j+1],s)
            if word==0:
                self.assertEqual(int(s[0].count_nonzero()),0)
                expected=0
            elif j in (6,7,13,20):
                expected+=1
                self.assertFalse(torch.equal(before,s[0]))
            else:
                self.assertTrue(torch.equal(before,s[0]))
            self.assertAlmostEqual(s[-1].item(),math.exp(-expected/4),6)

    def test_chunk(self):
        torch.nn.init.normal_(self.net.send.weight,std=.02)
        y,u=self.net(self.v,self.tokens,self.net.initial(1))
        x,a=self.net(self.v[:,:7],self.tokens[:,:7],self.net.initial(1))
        alt=self.v.clone()
        alt[:,7:]+=100
        b,_=self.net(alt,self.tokens,self.net.initial(1))
        right,z=self.net(self.v[:,7:],self.tokens[:,7:],a)
        self.assertTrue(torch.equal(y[:,:7],b[:,:7]))
        torch.testing.assert_close(y,torch.cat((x,right),1))
        for q,r in zip(u,z,strict=True):
            torch.testing.assert_close(q,r)

    def test_neutral(self):
        other=Pen(32,"open",False)
        other.load_state_dict(self.net.state_dict())
        a,b=self.net(self.v,self.tokens,self.net.initial(1))
        c,d=other(self.v,self.tokens,other.initial(1))
        self.assertTrue(torch.equal(a,c))
        self.assertEqual(float(a.detach().abs().sum()),0.)
        self.assertTrue(torch.equal(b[-1],d[-1]))
        _,e=self.net(self.v[:,:14],self.tokens[:,:14],self.net.initial(1))
        _,f=other(self.v[:,:14],self.tokens[:,:14],other.initial(1))
        self.assertFalse(torch.equal(e[0],f[0]))
        copy=intervene((e,),"swap",(f,))[0]
        self.assertTrue(torch.equal(copy[0],f[0]))
        self.assertNotEqual(copy[0].data_ptr(),f[0].data_ptr())
        for p,q in zip(e[1:],copy[1:],strict=True):
            self.assertTrue(torch.equal(p,q))
        self.assertEqual(int(intervene((e,),"erase")[0][0].count_nonzero()),0)

    def test_contrast(self):
        p=torch.randn(2,4,17,requires_grad=True)
        ref=torch.zeros(2,4,dtype=torch.long)
        target=torch.full_like(ref,10|deck.ANSWER)
        a=paired(p,target,ref)
        self.assertEqual(float(a.detach()),0.)
        ref[1,2]=12
        b=paired(p,target,ref)
        expect=torch.nn.functional.softplus(1.+p[1,2,12]-p[1,2,10])
        self.assertTrue(torch.equal(b,expect))
        b.backward()
        self.assertEqual(int(p.grad.count_nonzero()),2)
        self.assertLess(p.grad[1,2,10],0.)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
