from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from book_cell import make,count
from book_glint import transplant
from fireside_run import restore,serialize,check_record
import candid_cases as c
from candid_scores import EXPECTED


class TestGlint(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(72)

    @torch.no_grad()
    def test_neutral(self):
        for size in ("small","medium"):
            parent=make("rail",size,False)
            x=torch.randint(8,4096,(2,27))
            x[:,:2]=torch.tensor([0,1])
            x[:,11:13]=torch.tensor([3,2])
            base,state=parent(x)
            numbers=[]
            for k in ("glint","haze"):
                net=make(k,size,False)
                transplant(net,parent)
                numbers.append(count(net))
                scores,trace=net(x)
                self.assertTrue(torch.equal(scores,base))
                self.assertEqual(check_record(state,trace[:net.depth]),0)
                self.assertEqual(sum(s.numel() for s in trace[-1])//2,14368)
                self.assertGreater(float(trace[-1][0].abs().sum()),0)
            self.assertEqual(*numbers)

    @torch.no_grad()
    def test_chunks(self):
        net=make("glint","small",False)
        for m in (net.intensity,net.couple,net.returning,net.spread):
            m.weight.normal_(0,.01)
        x=torch.randint(8,4096,(2,138))
        x[:,:2]=torch.tensor([0,1])
        x[:,81:83]=torch.tensor([3,2])
        x[:,102:105]=torch.tensor([3,1,163])
        x[1,49:51]=torch.tensor([0,1])
        x[0,124:126]=torch.tensor([0,1])
        y,carries=net(x)
        state=None
        parts=[]
        for i,j in zip((0,11,18,27,61,81,83,100,112,125),(11,18,27,61,81,83,100,112,125,138)):
            z,state=net(x[:,i:j],state)
            parts.append(z)
            if j==81:
                kept=state[-1][0].clone()
                copy=restore(serialize(state),net.initial(2))
                z1,t1=net(x[:,j:j+5],state)
                z2,t2=net(x[:,j:j+5],copy)
                self.assertTrue(torch.equal(z1,z2))
                self.assertEqual(check_record(t1,t2),0)
            if j in (83,100):
                self.assertTrue(torch.equal(kept,state[-1][0]))
        self.assertLess(check_record(carries,state),.00005)
        torch.testing.assert_close(torch.cat(parts,1),y,rtol=.00004,atol=.00005)
        single=None
        for i in range(23):
            z,single=net(x[:,i:i+1],single)
            torch.testing.assert_close(z,y[:,i:i+1],rtol=.00004,atol=.00005)
        x1=x.clone()
        x1[0,:124]=340
        alt,later=net(x1)
        self.assertTrue(torch.equal(alt[0,124:],y[0,124:]))
        self.assertTrue(torch.equal(alt[1],y[1]))
        x2=x.clone()
        x2[:,35:]=178
        self.assertTrue(torch.equal(y[:,:35],net(x2)[0][:,:35]))

    def test_effect(self):
        for kind in ("glint","haze"):
            net=make(kind,"small",False)
            x=torch.tensor([[0,1,87,46,234,576,322,3,2,146,14,3]])
            with torch.no_grad():
                net.intensity.weight.normal_(0,.01)
                net.spread.weight.normal_(0,.01)
            y,s=net(x)
            y[:,8:,576].mean().backward()
            for m in [net.intensity,net.fan,net.probe,net.spread]:
                self.assertGreater(float(m.weight.grad.abs().sum()),0)
            with torch.no_grad():
                # Erasing only these electrical contacts must affect the return.
                next_token=torch.tensor([[2]])
                erased=s[:-1]+(net.initial(1)[-1],)
                self.assertFalse(torch.equal(net(next_token,s)[0],net(next_token,erased)[0]))

    def test_candid(self):
        self.assertEqual(c.stamp(),EXPECTED)
        samples=list(c.visits())
        self.assertEqual(len(samples),48)
        self.assertTrue(all(a[2][1:]==b[2][1:] for a,b in zip(samples[::2],samples[1::2],strict=True)))
        self.assertTrue(c.judge(("ask","Xan"),"What does Xan want?"))
        self.assertFalse(c.judge(("ask","Xan"),"When? Why Xan?"))
        self.assertFalse(c.judge(("late","B"),"A or B."))
        self.assertTrue(c.judge(("count","4"),"Four."))
        self.assertFalse(c.judge(("hold",),"Yes, I'll do it."))
        self.assertFalse(c.judge(("write","Lark","flag"),"Lark saw a flag."))


if __name__=="__main__":
    unittest.main()
