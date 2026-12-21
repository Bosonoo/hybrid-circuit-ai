"""Checks for TRESTLE, including matched history perturbations and single-step recurrence."""
import sys
from pathlib import Path
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trestle_cases as cases
import trestle_fit as fit
import trestle_play as page
from trestle_cell import Contacts
from book_cell import count


class ContactTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(700)
        torch.set_num_threads(1)
        self.v=torch.randn(2,15,32)
        self.t=torch.tensor([[0,1,8,9,10,11,3,2,18,3,1,81,71,19,12]]*2)
        self.net=Contacts(32,"product",False)

    def test_neutral(self):
        out,state=self.net(self.v,self.t,self.net.initial(2))
        assert count(self.net)==256*32+82560
        self.assertEqual(sum(x.numel() for x in state),2*257)
        self.assertFalse(bool(out.ne(0.).any()))
        out.sum().backward()
        self.assertTrue(bool(self.net.send.weight.grad.abs().sum()>0))
        self.assertEqual(float(self.net.contacts.weight.grad.abs().sum()),0.)
        torch.nn.init.normal_(self.net.send.weight,std=.02)
        self.net.zero_grad(set_to_none=True)
        y,_=self.net(self.v,self.t,self.net.initial(2))
        y.sum().backward()
        self.assertTrue(bool(self.net.contacts.weight.grad.abs().sum()>0))

    def test_timing(self):
        for k in cases.COURSES:
            net=Contacts(32,k,False)
            torch.nn.init.normal_(net.send.weight,std=.02)
            full,z=net(self.v,self.t,net.initial(2))
            y=[]
            s=net.initial(2)
            for time in range(self.t.shape[1]):
                seen=s
                q,s=net(self.v[:,time:time+1],self.t[:,time:time+1],s)
                y.append(q)
                if time in (6,7,8,9,10):
                    self.assertTrue(torch.equal(s[0],seen[0]) and torch.equal(s[1],seen[1]))
            torch.testing.assert_close(torch.cat(y,1),full)
            for first,second in zip(s,z,strict=True):
                torch.testing.assert_close(first,second)
            _,cleared=net(self.v[:,:1],self.t[:,:1],s)
            self.assertTrue(all(v.count_nonzero().item()==0 for v in cleared))

    def test_only_deposit(self):
        net=Contacts(32,"addition",False)
        net.load_state_dict(self.net.state_dict())
        _,a=net(self.v,self.t,net.initial(2))
        _,b=self.net(self.v,self.t,net.initial(2))
        self.assertTrue(torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]))
        self.assertFalse(torch.equal(a[0],b[0]))
        for value in a+b:
            self.assertLessEqual(float(value.detach().abs().max()),1.)

    def test_program(self):
        self.assertEqual(cases.lock(),fit.SEAL)
        for seed in (1,2,3):
            for u in range(35):
                sets=[cases.stream(seed,u,k) for k in range(4)]
                for k,(q,j,scene,req,pair) in enumerate(sets):
                    self.assertNotEqual(pair[0][1],pair[1][1])
                    for _,c,d,_ in cases.EVALUATION:
                        self.assertNotEqual(set(scene[4:6]),set(c))
                        self.assertNotEqual(set(scene[6:8]),set(d))
                    if q==6:
                        self.assertEqual(j[0],j[1])
                        self.assertNotEqual(req[0],req[1])
                        self.assertEqual(j[0]^sets[k^1][1][0],4)
                        for text,y in pair:
                            asked=[v for v in range(2) if text.endswith(req[v])]
                            self.assertEqual(len(asked),1)
                            self.assertEqual(y,scene[6+(cases.bits(j[0])[2]^asked[0])])
                    else:
                        self.assertEqual(req[0],req[1])
                        self.assertEqual((j[0]^j[1]).bit_count(),1)

    def test_evaluation(self):
        for i in range(3):
            _,cols,rooms,_=cases.EVALUATION[i]
            for j in range(64):
                if cases.bits(j)[4]:
                    continue
                for version in cases.exam.TELLINGS:
                    doc=cases.account(i,j,version)
                    if i==0:
                        self.assertEqual(doc,cases.exam.tell(j,version))
                    for side in (0,1):
                        place=cases.expected(i,j,side)
                        self.assertIn(f"{cols[side]} case "+("went" if version=="plain" else "travelled")+f" to the {place}.",doc)
                        for w in (0,1,2):
                            q=cases.challenge(i,w,side)
                            self.assertIn(cols[side],q)
                            if w==1:
                                self.assertEqual(q,"What is the final destination of the case coloured "+cols[side]+"? Answer in one word.")
                            if i==0 and side==0 and w<2:
                                self.assertEqual(q,cases.exam.ask(w,6))


if __name__=="__main__":
    unittest.main()
