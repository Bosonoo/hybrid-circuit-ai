"""Development checks for the multi-pass conductance study."""
from collections import Counter
from random import Random
from unittest import TestCase

import torch
from book_cell import make,count
from book_crossbar import transplant
from book_paths import problem
from crossbar_cases import FAMILIAR,UNSEEN,cases,proof
from fireside_run import serialize,restore,check_record


class MultiPass(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(36877)
        self.x=torch.tensor([[0,1,51,34,233,3,2,8,9,3,1,1,14,67,80,3,2],
                             [0,1,11,313,517,3,2,8,13,3,1,25,40,99,33,3,2]])

    def arm(self,name="crossbar"):
        n=make(name,"small",False)
        with torch.no_grad():
            n.spread.weight.normal_(0,.008)
        return n

    def test_charge(self):
        for kind in ("parallel","crossbar"):
            net=self.arm(kind)
            s=net.initial(2)
            for j,w in enumerate(self.x.unbind(1)):
                _,t=net(w[:,None],s)
                a,b=s[-1][0],t[-1][0]
                self.assertLessEqual(float(b.detach().abs().max()),1.)
                if j in (2,3,4,12,13,14):
                    self.assertGreater((a!=b).sum().item(),0)
                elif j!=11:
                    self.assertTrue(torch.equal(a,b))
                s=t
            y,t=net(torch.zeros(2,1,dtype=torch.long),s)
            self.assertEqual(t[-1][0].count_nonzero().item(),0)
            self.assertTrue(torch.equal(y,net(torch.zeros(2,1,dtype=torch.long))[0]))

    def test_neutral(self):
        core=make("rail","small",False)
        y,s=core(self.x)
        arms=[make(name,"small",False) for name in ("parallel","crossbar")]
        self.assertEqual(count(arms[0]),count(arms[1]))
        for net in arms:
            transplant(net,core)
            v,p=net(self.x)
            self.assertTrue(torch.equal(y,v))
            self.assertEqual(check_record(s,p[:-1]),0.)
            self.assertEqual(p[-1][0].shape,(2,6144))
            self.assertEqual(p[-1][1].shape,(2,1))
            v[:,-1,:48].square().mean().backward()
            for block in (net.spread,net.coupling):
                self.assertGreater(block.weight.grad.abs().max().item(),0.)

    def test_both_paths(self):
        x=self.x
        for name in ("parallel","crossbar"):
            net=self.arm(name)
            z,s=net(x)
            z[:,-1,:32].square().mean().backward()
            for block in (net.spread,net.load,net.sent,net.start,net.rate,net.returning):
                grad=block.weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().max().item(),0.)
            net.cycles=1
            one,u=net(x)
            net.disconnected=True
            gone,w=net(x)
            self.assertFalse(torch.equal(z,one))
            self.assertFalse(torch.equal(one,gone))
            # The write contacts are upstream of the first crossbar read.
            self.assertTrue(torch.equal(s[-1][0],u[-1][0]))
            self.assertTrue(torch.equal(s[-1][0],w[-1][0]))

    @torch.inference_mode()
    def test_source(self):
        a,b=self.arm(),self.arm("parallel")
        b.load_state_dict(a.state_dict())
        x=self.x
        ya,sa=a(x)
        yb,sb=b(x)
        self.assertTrue(torch.equal(sa[-1][0],sb[-1][0]))
        self.assertFalse(torch.equal(ya,yb))
        a.cycles=b.cycles=1
        self.assertTrue(torch.equal(a(x)[0],b(x)[0]))
        # Swapping only the conductance matrices must change at least one
        # output, without changing any past logits or the current token.
        s=sa[:-1]+((sa[-1][0].flip(0),sa[-1][1]),)
        self.assertFalse(torch.equal(a(x[:,6:7],sa)[0],a(x[:,6:7],s)[0]))
        future=x.clone()
        future[:,13]=198
        self.assertTrue(torch.equal(a(x)[0][:,:13],a(future)[0][:,:13]))

    @torch.inference_mode()
    def test_live(self):
        for k in ("parallel","crossbar"):
            net=self.arm(k)
            x=self.x
            y,s=net(x)
            _,p=net(x[:,:4])
            q=restore(serialize(p),net.initial(len(x)))
            a,u=net(x[:,4:],p)
            b,v=net(x[:,4:],q)
            self.assertTrue(torch.equal(a,b))
            self.assertEqual(check_record(u,v),0.)
            self.assertLess(check_record(s,u),1.e-5)
            torch.testing.assert_close(y[:,4:],a,rtol=3.e-5,atol=1.e-5)
            rows=[]
            prev=None
            for col in x.unbind(1):
                z,prev=net(col[:,None],prev)
                rows.append(z)
            torch.testing.assert_close(y,torch.cat(rows,1),rtol=3.e-5,atol=1.e-5)
            self.assertLess(check_record(s,prev),1.e-5)

    def test_cases(self):
        self.assertEqual(proof(),"3718b553dd6d87c6ff0c97d91094491f775baebfa32750d5a8e4ddf176b75100")
        panel=list(cases())
        for d in panel:
            word=d["start"]
            for _ in range(d["depth"]):
                word,=[t for f,t in d["edges"] if f==word]
            self.assertEqual(word,d["target"])
            self.assertIn(word,(FAMILIAR,UNSEEN)[d["novel"]])
        self.assertEqual(set(Counter((d["novel"],d["depth"]) for d in panel).values()),{64})
        r=Random(1729)
        found=set()
        for _ in range(2000):
            (k,x),(j,y)=problem(r)
            self.assertEqual(k,j)
            self.assertLessEqual(int(k[-1]),3)
            self.assertEqual(x[1:-1],y[1:-1])
            self.assertNotEqual(x[-1],y[-1])
            self.assertEqual(sorted(x[0][1].split()),sorted(y[0][1].split()))
            found.update([x[-1][1],y[-1][1]])
        self.assertEqual(found,set(FAMILIAR))
