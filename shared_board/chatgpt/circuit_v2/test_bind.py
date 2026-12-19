"""Causal, stability and credit tests for the matched BIND study."""
import io
import math
from pathlib import Path
import sys
from unittest import TestCase
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from book_cell import make,count,norm
from book_bind import Bind,transplant


def perturbed(choice=True):
    net=Bind(fast=False,selective=choice)
    with torch.no_grad():
        net.via.weight.normal_(0.,.034)
        net.coupling.weight.normal_(0.,.028)
    return net


class Binder(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(11862)
        self.ids=torch.tensor([[0,1,27,31,27,3,2,342,56,3,1,61,500,3,2],
                               [0,1,75,72,3,2,325,3,0,1,42,3,2,568,3]])

    def close(self,a,b):
        for x,y in zip(a,b,strict=True):
            for left,right in zip(x,y,strict=True):
                torch.testing.assert_close(left,right,rtol=6.e-5,atol=5.e-6)

    def test_neutral(self):
        ref=make("rail",fast=False)
        for arm in ("bind","pool"):
            net=make(arm,fast=False)
            self.assertEqual(count(net)-count(ref),385*ref.d)
            self.assertEqual(sum(u.numel() for u in net.initial(1)[-1]),6146)
            transplant(net,ref)
            a,b=ref(self.ids)
            x,y=net(self.ids)
            self.assertTrue(a.equal(x))
            self.close(b,y[:-1])
            with self.assertRaises(ValueError):
                transplant(perturbed(),ref)

    def test_continuation(self):
        for selective in (False,True):
            net=perturbed(selective)
            ids=torch.cat([self.ids,torch.ones(2,1).long(),torch.randint(8,4096,(2,39)),
                           torch.tensor([[3,2,433],[3,2,448]])],1)
            current=torch.randn(2,ids.size(1),net.d)*.18
            full,expected=net(ids,None,current)
            for cuts in ([1,3,9,14,22,39,56,ids.size(1)],range(1,ids.size(1)+1)):
                row=[]
                prev=None
                k=0
                for end in cuts:
                    out,prev=net(ids[:,k:end],prev,current[:,k:end])
                    if end==22:
                        f=io.BytesIO()
                        torch.save(prev,f)
                        f.seek(0)
                        prev=torch.load(f,weights_only=True)
                    row.append(out)
                    k=end
                torch.testing.assert_close(full,torch.cat(row,1),atol=1.e-5,rtol=7.e-5)
                self.close(expected,prev)

    def test_no_future(self):
        for arm in (True,False):
            net=perturbed(arm)
            a,_=net(self.ids)
            other=self.ids.clone()
            other[0,9:]=torch.tensor([15,1,1008,3,2,16])
            b,_=net(other)
            self.assertTrue(a[0,:9].equal(b[0,:9]))
            self.assertTrue(a[1].equal(b[1]))
            current=torch.randn(*self.ids.shape,net.d,requires_grad=True)
            out,_=net(self.ids,current=current)
            out[0,6,8].backward()
            self.assertEqual(current.grad[1].count_nonzero(),0)
            self.assertEqual(current.grad[0,7:].count_nonzero(),0)
            self.assertGreater(current.grad[0,:7].abs().sum().item(),0.)

    def test_charge(self):
        net=perturbed()
        a=torch.tensor([[0,1,22,55,22]])
        _,s=net(a)
        bank=s[-1][0].view(32,192)
        self.assertEqual(bank[:-2].count_nonzero(),0)
        want=torch.tanh(.62*norm(net.embedding(a)*math.sqrt(net.d))[0,2:,:128])
        self.assertTrue(bank[-2:,64:].equal(want[:2]))
        _,s=net(torch.tensor([[3]]),s)
        bank=s[-1][0].view(32,192)
        self.assertTrue(bank[-3:,64:].equal(want))
        self.assertFalse(bank[-1,:64].equal(bank[-3,:64]))
        _,after=net(torch.tensor([[2,35,10,10,4000,3]]),s)
        self.assertTrue(after[-1][0].equal(s[-1][0]))
        _,fresh=net(torch.tensor([[0]]),after)
        self.assertFalse(any(x.count_nonzero() for x in fresh[-1]))

    def test_overflow(self):
        net=perturbed()
        seq=torch.cat([torch.tensor([0,1]),torch.arange(33,105),torch.tensor([3,2])])[None]
        _,final=net(seq)
        bank=final[-1][0].view(32,192)
        expected=torch.tanh(.62*norm(net.embedding(seq)*math.sqrt(net.d))[0,-34:-2,:128])
        self.assertTrue(bank[:,64:].equal(expected))
        self.assertLessEqual(bank.abs().max(),1.)

    def test_plate(self):
        probe=torch.randn(1,1,256)
        rows=torch.randn(1,3,192)
        active=torch.ones(1,1,3,dtype=torch.bool)
        swapped=rows.clone()
        swapped[:,:,64:]=rows.flip(1)[:,:,64:]
        for selective in [True,False]:
            net=perturbed(selective)
            old=net.response(probe,rows,active)
            new=net.response(probe,swapped,active)
            self.assertEqual(torch.allclose(old,new,rtol=1.e-5,atol=1.e-6),not selective)
            self.assertFalse(net.response(probe,rows,~active).count_nonzero())

    def test_trainable(self):
        for arm in ("bind","pool"):
            net=make(arm,fast=False)
            opt=torch.optim.Adam(net.parameters(),lr=.0003)
            for i in range(2):
                opt.zero_grad()
                logits,_=net(self.ids)
                logits[:,:,19].mean().backward()
                for layer in [net.contact,net.probe,net.via,net.coupling]:
                    g=layer.weight.grad
                    self.assertTrue(torch.isfinite(g).all())
                    self.assertEqual(g.count_nonzero().item()>0,i>0 or layer in (net.via,net.coupling))
                opt.step()
