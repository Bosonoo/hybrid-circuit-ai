"""No target or length request enters the time bank."""
import unittest

import torch
from book_cell import make,count,detached
from book_cadenza import transplant


class CurrentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(79141)
        self.tokens=torch.tensor([[0,1,32,50,3,2,91,99,104,3,1,63,32,3,2,15],
                                  [0,1,81,3,2,66,15,3,0,1,54,3,2,22,58,28]])
        self.net=make("cadenza",fast=False)

    def test_parent(self):
        raw=make(fast=False)
        transplant(self.net,raw)
        with torch.no_grad():
            reference,_=raw(self.tokens)
            y,_=self.net(self.tokens)
        self.assertTrue(torch.equal(reference,y))
        self.assertEqual(count(self.net),count(make("stanza",fast=False)))
        self.assertEqual(count(self.net)-count(make("rivet",fast=False)),(128+160*2)*raw.d)

    def test_clock(self):
        _,live=self.net(self.tokens[:,:9])
        self.assertEqual(live[-1][2].tolist(),[[1.],[0.]])
        v=live[-1][1]
        torch.testing.assert_close(v[0],1-self.net.retention**3)
        self.assertTrue((v[0,1:]<v[0,:-1]).all())
        _,anchor=self.net(self.tokens[:,:6])
        # Matrix products on different batch lengths can round differently.
        # A sustained value itself must stay bit-for-bit unchanged.
        _,resumed=self.net(self.tokens[:,6:9],anchor)
        self.assertTrue(torch.equal(anchor[-1][0][0],resumed[-1][0][0]))
        torch.testing.assert_close(anchor[-1][0][0],live[-1][0][0],atol=2e-5,rtol=1e-5)
        self.assertEqual(live[-1][0][1].abs().sum().item(),0.)
        self.assertEqual(v[1].abs().sum().item(),0.)
        _,stanza=make("stanza",fast=False)(self.tokens[:,:9])
        self.assertTrue(stanza[-1][1][0].eq(1.).all())
        self.assertTrue(stanza[-1][1][1].eq(0.).all())

    def test_split(self):
        torch.nn.init.normal_(self.net.returning.weight,std=.04)
        torch.nn.init.normal_(self.net.couple.weight,std=.015)
        with torch.no_grad():
            direct,end=self.net(self.tokens)
            old=None
            whole=[]
            for a,b in ((0,5),(5,6),(6,8),(8,10),(10,11),(11,16)):
                logits,old=self.net(self.tokens[:,a:b],old)
                whole.append(logits)
            torch.testing.assert_close(torch.cat(whole,1),direct,atol=3e-5,rtol=2e-5)
            for aa,bb in zip(old,end,strict=True):
                for lhs,rhs in zip(aa,bb,strict=True):
                    torch.testing.assert_close(lhs,rhs,atol=2e-5,rtol=1e-5)
            other=self.tokens.clone()
            other[:,8:]=66
            self.assertTrue(torch.equal(direct[:,:8],self.net(other)[0][:,:8]))

    def test_reset_and_idle(self):
        torch.nn.init.normal_(self.net.returning.weight,std=.04)
        with torch.no_grad():
            y,_=self.net(self.tokens)
            sub,_=self.net(self.tokens[1:,8:])
            torch.testing.assert_close(sub[0],y[1,8:],rtol=2e-5,atol=3e-5)
            _,a=self.net(self.tokens[:,:7])
            paused=detached(a)
            for x,p in zip(a,paused,strict=True):
                self.assertTrue(all(torch.equal(i,j) for i,j in zip(x,p,strict=True)))
            _,z=self.net(torch.tensor([[3],[3]]),paused)
            self.assertTrue(all(not f.count_nonzero().item() for f in z[-1]))

    def test_intervention(self):
        torch.nn.init.normal_(self.net.returning.weight,std=.04)
        with torch.no_grad():
            y,_=self.net(self.tokens)
            self.net.timed=False
            z,_=self.net(self.tokens)
            at_onset=self.tokens<4
            # Subsequent turns may inherit a different prior state.
            self.assertTrue(torch.equal(y[:,:5],z[:,:5]))
            self.assertTrue(at_onset[0,5])
            self.assertGreater((y[0,7]-z[0,7]).abs().max().item(),1.e-4)

    def test_grad(self):
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001)
        for step in range(2):
            opt.zero_grad()
            self.net(self.tokens)[0][:,-1,12].mean().backward()
            self.assertGreater(self.net.returning.weight.grad.norm().item(),0.)
            if step:
                self.assertGreater(self.net.imprint.weight.grad.norm().item(),0.)
                self.assertGreater(self.net.access.weight.grad.norm().item(),0.)
            opt.step()


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
