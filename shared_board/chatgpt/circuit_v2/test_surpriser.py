"""Test the competition separately from any scheduled test response."""
import unittest
import torch
from torch.nn import functional as F
from surpriser_cell import (Competition,FIELD,PATHS,STEPS,GAIN,score_for,likelihood,
                            CHANNELS)
from surpriser_cases import N,GROUP,order
from surpriser_fit import start,update,raw_weights
from surpriser_tape import Course,HISTORY


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(387)

    def test_exact_likelihood(self):
        net=Competition().double()
        x=torch.randn(7,3,PATHS,16,dtype=torch.float64,requires_grad=True)
        y=torch.randint(4096,(7,3))
        a=score_for(x,y,net.alphabet,net.patterns)
        b=(GAIN*F.linear(x,net.alphabet)).log_softmax(-1)
        keep=b.gather(-1,y[:,:,None,None].expand(7,3,PATHS,1)).squeeze(-1)
        torch.testing.assert_close(a,keep,rtol=1e-12,atol=1e-11)
        left,=torch.autograd.grad(a.sum(),x)
        right,=torch.autograd.grad(keep.sum(),x)
        torch.testing.assert_close(left,right,rtol=1e-12,atol=1e-11)

    def test_causal_and_marginal(self):
        q=torch.randn(5,PATHS,dtype=torch.double).log_softmax(-1)
        selected=torch.randn(5,12,PATHS,dtype=torch.double).log_softmax(-1)
        mask=torch.arange(12)[None,:]<torch.arange(6,11)[:,None]
        keep=likelihood(q,selected,mask,True)
        baseline=likelihood(q,selected,mask,False)
        torch.testing.assert_close((keep*mask).sum(-1),
                (q+(selected*mask[...,None]).sum(1)).logsumexp(-1))
        torch.testing.assert_close(baseline,(q[:,None]+selected).logsumexp(-1))
        other=selected.clone()
        other[:,6:]=0.
        self.assertTrue(torch.equal(keep[:,:6],likelihood(q,other,mask,True)[:,:6]))
        self.assertFalse(torch.equal(keep[:,2:],baseline[:,2:]))

    def test_real_echo(self):
        net=Competition().double()
        n=11
        p=torch.randn(n,PATHS,dtype=torch.double).log_softmax(-1)
        s=torch.randn(n,STEPS,PATHS,CHANNELS,dtype=torch.double)
        mark=torch.randint(4096,(n,STEPS))
        LL=score_for(s,mark,net.alphabet,net.patterns)
        full=likelihood(p,LL,torch.ones(n,STEPS,dtype=torch.bool),True)
        q=p
        for t in range(STEPS):
            prev=mark[:,t-1] if t else torch.zeros(n,dtype=torch.long)+2
            q=net.step(p,s,q,prev,t,True)
            other=net.step(p,s,q,prev,t,False)
            self.assertTrue(torch.equal(other,p))
            torch.testing.assert_close((q+LL[:,t]).logsumexp(-1),full[:,t])
        self.assertFalse(torch.equal(net.step(p,s,p,mark[:,0],1,True),
                                     net.step(p,s,p,mark[:,1],1,True)))

    def test_identity_and_order(self):
        net=Competition()
        z=torch.randn(3,FIELD)
        logits=torch.randn(3,4)
        beta,step=net.at(z)
        self.assertFalse(step.any())
        self.assertTrue(torch.equal(net.menu(z,logits),logits))
        self.assertEqual(beta.shape,(3,PATHS))
        for seed in (1,2,3):
            plan=torch.from_numpy(order(seed))
            self.assertTrue(torch.equal(plan,torch.from_numpy(order(seed))))
            for j,k in enumerate([4,4,1,1]):
                count=plan[:,j].flatten().bincount()
                self.assertEqual(len(count),k*N)
                self.assertEqual(int(count.min()),int(count.max()))

    def test_independent_wait(self):
        z=torch.randn(7*N,HISTORY,FIELD)
        signal=torch.randn(7*N,HISTORY,STEPS,CHANNELS)
        menu=torch.randn(7*N,HISTORY,4)
        live=torch.ones(7*N,HISTORY,dtype=torch.bool)
        target=torch.randint(4096,(N,4,STEPS))
        guide=torch.randint(4,(7*N,HISTORY))
        items=Course(z,signal,menu,live,target,guide)
        plan=torch.from_numpy(order(2))
        a,b=start(2)
        c,d=start(2)
        for t in range(8):
            result=update(a,b,items,plan[t],True,1+t)
            base=update(c,d,items,plan[t],False,1+t)
            self.assertEqual(result["wait"],base["wait"])
        self.assertNotEqual(raw_weights(a),raw_weights(c))


if __name__=="__main__":
    unittest.main()
