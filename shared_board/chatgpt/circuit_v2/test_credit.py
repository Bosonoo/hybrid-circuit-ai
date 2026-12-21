"""Eligibility tests use generated training inputs. No held answer or checkpoint needed."""
from pathlib import Path
import sys
import unittest
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import credit_cell as c
import credit_cases as cases
from scriptorium_cell import Pen
from book_scan import serial


def near(x,y):
    torch.testing.assert_close(x,y,atol=2.e-5,rtol=3.e-4)


def trial(seed,mode,offset):
    torch.manual_seed(190103+seed)
    n,m,length=4,7,13
    # The partial here differentiates a common displacement of the actual
    # linear map at every tick, including when the weights differ by block.
    w=torch.zeros(2*m,m+1,requires_grad=True)
    start=torch.randn(n,m)
    totals=0.
    estimate=0.
    entry=torch.zeros(n,2*m,m+1)
    previous=None
    errors=[]
    for i in range(4):
        fixed=torch.randn_like(w)*.31
        u=torch.randn(n,length,m)
        last=torch.cat((u,torch.ones(n,length,1)),2)
        a,b=F.linear(last,fixed+w).chunk(2,2)
        g=b.sigmoid()
        q=a.tanh()
        permit=torch.rand_like(q)
        permit[:,1]=0.
        permit[3]=0.
        reset=torch.zeros_like(q,dtype=torch.bool)
        if i==2:
            reset[1,5]=True
            permit[1,5]=0.
        r=permit*g
        h=(1.-r).masked_fill(reset,0.)
        x=serial(h,r*q,start)
        draw=torch.randn_like(x)
        if mode=="later" and i!=3:
            draw.zero_()
        totals=totals+(x*draw).sum()
        # Compare the derivative of a terminal state with the eligibility.
        updated=c.advance(entry,start,u,q,g,r,h,x)
        assert not updated.requires_grad
        probe=torch.randn_like(x[:,-1])
        if offset:
            probe[[0,1,2]]=0.
        target=torch.autograd.grad((x[:,-1]*probe).sum(),w,retain_graph=True)[0]
        current=c.partial(updated,probe)
        near(current,target)
        errors.append(float((current-target).abs().max()))
        if offset:
            assert torch.count_nonzero(current)==0
        # Compare actual sums of independent block losses, detached plus transfer.
        port=start.detach().requires_grad_(True)
        y=serial(h,r*q,port)
        here,dv=torch.autograd.grad((y*draw).sum(),(w,port),retain_graph=True)
        estimate=estimate+here+c.partial(entry,dv)
        entry=updated
        start=x[:,-1]
    total_grad=torch.autograd.grad(totals,w)[0]
    near(total_grad,estimate)
    errors.append(float((total_grad-estimate).abs().max()))
    return max(errors)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact(self):
        errors=[trial(seed,mode,offset) for mode in ("all","later")
                for seed in (1,2,3) for offset in (True,False)]
        print("max FP32 difference",max(errors))

    def test_reset(self):
        n,t,d=3,4,2
        new=torch.randn(n,t,d)
        hold=torch.ones_like(new)
        hold[1,2]=0.
        zeros=torch.zeros_like(new)
        before=torch.randn(n,d)
        series=serial(hold,zeros,before)
        e=torch.randn(n,2*d,d+1)
        after=c.advance(e,before,new,zeros,zeros,zeros,hold,series)
        self.assertEqual(int(after[1].count_nonzero()),0)
        self.assertTrue(torch.equal(after[[0,2]],e[[0,2]]))

    def test_derivative(self):
        # Delayed loss in a block with no new writes is blind to the update
        # when the ordinary graph is cut. Restore only its missing derivative.
        torch.manual_seed(82734)
        d=24
        layer=c.Learn(d,"early",False)
        with torch.no_grad():
            layer.send.weight.normal_(std=.02)
        original=Pen(d,"early",False)
        original.load_state_dict(layer.state_dict())
        x=torch.randn(2,9,d)
        token=torch.tensor([[0,1,15,3,2,12,3,1,99],[0,2,24,27,3,1,11,13,45]])
        z=torch.randn(2,5,d)
        look=torch.tensor([[18,3,2,3,1],[33,3,2,3,1]])
        exact,s=original(x,token,original.initial(2))
        target,_=original(z,look,s)
        error=torch.randn_like(target)
        (target*error).sum().backward()
        e=c.zero(layer,2)
        self.assertEqual(e.numel(),2*c.SIZE)
        beginning=layer.initial(2)
        beginning[0].requires_grad_(True)
        out,state=layer(x,token,beginning)
        self.assertTrue(torch.equal(out,exact))
        self.assertTrue(all(torch.equal(i,j) for i,j in zip(s,state,strict=True)))
        (out*0.).sum().backward()
        e,sizes=layer.finish(e,beginning[0])
        self.assertEqual(float(sizes[0]),0.)
        self.assertGreater(float(e.abs().sum()),.1)
        layer.zero_grad(set_to_none=True)
        prev=tuple(q.detach() for q in state)
        prev[0].requires_grad_(True)
        pred,_=layer(z,look,prev)
        self.assertTrue(torch.equal(pred,target))
        (pred*error).sum().backward()
        self.assertEqual(int(layer.update.weight.grad.count_nonzero()),0)
        new,sizes=layer.finish(e,prev[0])
        self.assertTrue(torch.equal(e,new))
        self.assertGreater(float(sizes[0]),.01)
        near(layer.update.weight.grad,original.update.weight.grad)
        near(layer.update.bias.grad,original.update.bias.grad)

    def test_detached(self):
        torch.manual_seed(112)
        d=13
        base=Pen(d,"early",False)
        with torch.no_grad():
            base.send.weight.normal_(std=.013)
        observer=c.Learn(d,"early",False)
        observer.load_state_dict(base.state_dict())
        stream=torch.tensor([[0,1,45,3,2,10,11,12],[0,2,16,3,1,46,12,3]])
        x=torch.randn(*stream.size(),d)
        y=torch.randn_like(x)
        for net in (base,observer):
            entry=net.initial(len(stream))
            entry[0].requires_grad_(True)
            value,_=net(x,stream,entry)
            (y*value).sum().backward()
            if net is observer:
                moved,xs=net.finish(c.zero(net,len(stream)),entry[0])
                self.assertEqual(float(xs[0]),0.)
            torch.optim.AdamW(net.parameters(),lr=.00012).step()
        self.assertTrue(all(torch.equal(u,v) for u,v in zip(base.parameters(),observer.parameters(),strict=True)))

    def test_cases(self):
        self.assertEqual(cases.lock(),"287f5baf42691c1daf68191f4f56f11cc27815aad90d82f420be90365f817405")
        self.assertEqual(len(set(cases.prompts("remix"))),4)
        self.assertTrue(cases.carry("remix"))
        for p in cases.old.PANEL:
            self.assertEqual(cases.cases(p),cases.old.cases(p))
            self.assertEqual(cases.questions(p),cases.old.questions(p))
            self.assertEqual(cases.prompts(p),cases.old.prompts(p))


if __name__=="__main__":
    unittest.main()
