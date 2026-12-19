"""Language DUET. The earlier motor geometry checks live in test_duet."""
from unittest import TestCase
from random import Random
import torch
from book_cell import make,count
from book_duet import role,transplant
from book_voicework import siblings
from fireside_run import serialize,restore,check_record


class Voices(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(174145)

    def test_neutral(self):
        core=make("rail","small",False)
        y=torch.tensor([[0,1,56,67,321,3,2,52,62,3],[0,1,46,32,3,2,45,64,60,3]])
        ref,old=core(y)
        runs=[make(k,"small",False) for k in ("rivet","duet","chorus")]
        self.assertEqual(len(set(map(count,runs))),1)
        for model in runs[1:]:
            transplant(model,core)
            scores,s=model(y)
            self.assertTrue(torch.equal(scores,ref))
            self.assertEqual(check_record(old,s[:-1]),0.)
            self.assertEqual(sum(a.numel() for a in s[-1]),2*6145)

    def test_hold(self):
        x=torch.tensor([[0,1,11,12,3,2,13,14,3,11,12,11,12,0]])
        mark=role(x,torch.tensor([[-1.]]))
        self.assertEqual(mark[0].tolist(),[0,1,1,1,0,-1,-1,-1,0,0,0,0,0,0])
        for kind in ("duet","chorus"):
            net=make(kind,"small",False)
            old=net.initial(1)
            for j,word in enumerate(x.unbind(1)):
                _,s=net(word[:,None],old)
                a,b=(v[-1][0].reshape(32,192) for v in (s,old))
                if j==x.size(1)-1:
                    self.assertEqual(a.abs().max().item(),0.)
                elif j in {2,3,6,7}:
                    side=int(j>=6)
                    self.assertTrue((a[side::2]!=b[side::2]).any())
                    self.assertEqual(torch.equal(a[1-side::2],b[1-side::2]),kind=="duet")
                else:
                    self.assertTrue(torch.equal(a,b))
                self.assertLessEqual(a.abs().max().item(),1.)
                old=s

    def test_replay(self):
        x=torch.randint(8,4096,(6,45))
        for i,k in ((0,1),(12,2),(24,1),(39,2)):
            x[:,i:i+2]=torch.tensor([3 if i else 0,k])
        x[1::2,30:32]=torch.tensor([0,1])
        for kind in ("duet","chorus"):
            net=make(kind,"small",False)
            with torch.no_grad():
                net.couple.weight.normal_(0,.01)
            with torch.inference_mode():
                y,s=net(x)
                _,p=net(x[:,:20])
                q=restore(serialize(p),net.initial(6))
                a,u=net(x[:,20:],p)
                b,v=net(x[:,20:],q)
                self.assertTrue(torch.equal(a,b))
                self.assertEqual(check_record(u,v),0.)
                self.assertLess(check_record(s,u),1.e-5)
                torch.testing.assert_close(y[:,20:],a,rtol=3.e-5,atol=1.e-5)
                prior=None
                rows=[]
                for col in x.unbind(1):
                    z,prior=net(col[:,None],prior)
                    rows.append(z)
                torch.testing.assert_close(y,torch.cat(rows,1),rtol=3.e-5,atol=1.e-5)
                self.assertLess(check_record(s,prior),1.e-5)

    def test_causality(self):
        model=make("duet","small",False)
        with torch.no_grad():
            model.couple.weight.normal_(0,.01)
        x=torch.tensor([[0,1,68,208,3,2,18,31,3,1,312,3,2]])
        y=x.clone()
        y[0,6]=9
        a,s=model(x)
        b,t=model(y)
        self.assertTrue(torch.equal(a[:,:6],b[:,:6]))
        self.assertFalse(torch.equal(a[:,-1],b[:,-1]))
        a[0,-1,:16].square().mean().backward()
        for m in (model.couple,model.rate,model.address,model.contacts):
            self.assertTrue(torch.isfinite(m.weight.grad).all())
            self.assertGreater(m.weight.grad.abs().max().item(),0.)

    def test_opposite_histories(self):
        r=Random(78651)
        seen=set()
        for _ in range(1000):
            (m,a),(t,b)=siblings(r)
            self.assertEqual(m,t)
            self.assertEqual(a[::2],b[::2])
            self.assertNotEqual(a[1],b[1])
            seen.add(m)
            if m=="scene":
                self.assertEqual((a[1],b[1]),(a[-1],b[-1]))
                self.assertNotEqual(a[-3],b[-3])
        self.assertEqual(len(seen),9)
