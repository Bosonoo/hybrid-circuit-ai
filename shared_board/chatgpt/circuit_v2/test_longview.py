import sys
from pathlib import Path
import math
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_cell import make,count
from longview_cell import Longview,Goal,WIDTH
from longview_cases import flags,identity,scenes,marks
import longview_train as train


class TestLongview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(735)
        self.ids=torch.tensor([[0,1,2635,67,33,3,2,43,12,47,8,3,1,800,14,3,2],
                               [0,1,55,72,428,3,2,76,3,0,1,70,32,2332,125,3,2]])

    def test_identity(self):
        self.assertEqual(28,len(marks()))
        self.assertEqual(identity(),"63f5e2c08376ea80676b8e43fc23b88e9e8b40187d3c35f8c011c419edb83403")

    def test_neutral(self):
        for typ in ("rail","resgru"):
            net=make(typ,"small",False)
            example,expected=net(self.ids)
            for mode in ("fade","steady"):
                new=Longview(net,mode)
                result,state=new(self.ids)
                self.assertTrue(torch.equal(example,result))
                self.assertTrue(all(torch.equal(v,w) for a,b in zip(state[:-1],expected,strict=True)
                                    for v,w in zip(a,b,strict=True)))
                self.assertEqual(count(net)+115200,count(new))
                self.assertEqual(sum(x.numel() for x in state[-1]),258*2)

    def test_writes_and_decay(self):
        ids=torch.tensor([[0,1,34,3,2]+[38]*32+[3,1,22,3,2]])
        drive=torch.randn(1,ids.size(1),64)
        for mode in ("fade","steady"):
            torch.manual_seed(33041)
            g=Goal(64,mode,False)
            torch.nn.init.normal_(g.send.weight)
            _,s=g(drive[:,:3],ids[:,:3],g.initial(1))
            self.assertTrue(s[0].abs().sum()>0)
            _,u=g(drive[:,3:37],ids[:,3:37],s)
            self.assertTrue(torch.equal(s[0],u[0]))
            self.assertAlmostEqual(u[-1].item(),1. if mode=="steady" else math.exp(-1),places=6)
            _,v=g(drive[:,37:],ids[:,37:],u)
            self.assertFalse(torch.equal(s[0],v[0]))
            self.assertEqual(v[-1].item(),1.)
            _,z=g(drive[:,:1],ids[:,:1],v)
            self.assertTrue(torch.equal(z[0],torch.zeros_like(z[0])))
            self.assertEqual(z[-1].item(),0.)

    def test_segments(self):
        x=torch.randn(2,self.ids.size(1),32)
        g=Goal(32,"fade",False)
        torch.nn.init.normal_(g.send.weight,std=.2)
        out,end=g(x,self.ids,g.initial(2))
        for k in (2,4,5,9,10,12):
            a,s=g(x[:,:k],self.ids[:,:k],g.initial(2))
            b,t=g(x[:,k:],self.ids[:,k:],s)
            torch.testing.assert_close(torch.cat((a,b),1),out)
            for v,w in zip(t,end,strict=True):
                torch.testing.assert_close(v,w)
        alt=self.ids.clone()
        alt[:,12:]=1
        other,_=g(x,alt,g.initial(2))
        self.assertTrue(torch.equal(other[:,:12],out[:,:12]))

    def test_gradient_and_mask(self):
        net=Longview(make("rail","small",False),"steady")
        opt=torch.optim.AdamW(train.groups(net,False),lr=.0003)
        truth=torch.roll(self.ids,-1,1)
        y=torch.zeros(16,train.TICKS+1,dtype=torch.int32)
        y[:2,:self.ids.size(1)]=self.ids
        a,_=train.piece(y,1)
        b,_=train.piece(y|0xf000,1)
        self.assertTrue(torch.equal(a,b))
        for i in (1,2):
            opt.zero_grad(set_to_none=True)
            output,_=net(self.ids)
            loss,_=train.purpose(output,truth|0x8000)
            loss.backward()
            for k,p in net.goal.named_parameters():
                self.assertTrue(p.grad.isfinite().all())
                self.assertEqual(bool(p.grad.abs().max()>0),i==2 or k=="send.weight")
            opt.step()

    def test_award(self):
        d=next(scenes())
        def word(i):
            alpha="abcdefghijklmnopqrstuvwxyz"
            return "w"+alpha[i//676]+alpha[i//26%26]+alpha[i%26]
        series=[word(i) for i in range(1200)]
        series[99],series[900]=d["name"]+"'s",d["name"].lower()
        self.assertEqual(flags(d," ".join(series),"end")["mark"],1)
        self.assertEqual(flags(d," ".join(series),"limit")["mark"],0)
        series[-1]=d["twin"]
        self.assertEqual(flags(d," ".join(series),"end")["mark"],0)
        self.assertEqual(flags(d," ","end")["mark"],0)
        series[900]=word(101)
        self.assertEqual(flags(d," ".join(series),"end")["donor_only"],1)


if __name__=="__main__":
    unittest.main()
