"""STEWARD. Numerical checks on generated currents only."""
import unittest
import torch
from steward_cell import Permission,WIDTH,BOUND
from wholeword_cell import Region,INNER,ROWS,VALUE,pack,FEATURE


class TestSteward(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52731)
        self.net=Permission("row")
        self.base=Region("local")
        self.base.load_state_dict({k:v for k,v in self.net.state_dict().items()
                                   if k in self.base.state_dict()})
        self.field=torch.randn(5,2*INNER)
        self.hold=torch.rand(5,ROWS)
        self.new=torch.randn(5,ROWS,VALUE).tanh()*(1.-self.hold[:,:,None])
        self.prev=torch.randn_like(self.new).tanh()

    def test_neutral_and_gradient(self):
        counts=torch.tensor([[0,3,7],[1,4,5]])
        x=pack(torch.randn(int(counts.sum()),FEATURE),counts)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(self.base(x),self.net(x))))
        opt=torch.optim.AdamW(self.net.parameters(),lr=.003)
        for j in range(2):
            opt.zero_grad(set_to_none=True)
            self.net(x).active.sum().backward()
            self.assertGreater(float(self.net.influence.weight.grad.norm()),0.)
            for par in (self.net.signal.weight,self.net.offer.weight,self.net.compare.weight,self.net.keys):
                self.assertEqual(bool(par.grad.norm()>0),j==1)
            opt.step()

    def test_live_controls(self):
        with torch.no_grad():
            self.net.influence.weight.fill_(.3)
        base=self.base.integrate(self.field,self.hold,self.new,self.prev)
        def check(mode,prior):
            self.net.mode=mode
            return self.net.integrate(self.field,self.hold,self.new,prior)
        sample=check("row",self.prev)
        other=check("row",self.prev.roll(1,1))
        swapped=check("rotate",self.prev)
        self.assertTrue(torch.equal(other.keep,swapped.keep))
        self.assertFalse(torch.equal(other.bank,swapped.bank))
        anonymous=check("blind",self.prev)
        shadow=check("blind",self.prev.roll(1,1))
        self.assertTrue(torch.equal(anonymous.keep,shadow.keep))
        for result in (sample,other,swapped,anonymous):
            self.assertTrue(torch.equal(base.address,result.address))
            self.assertTrue(torch.equal(base.gate,result.gate))
            self.assertTrue((result.bank.abs()<=1.00001).all())
        self.assertFalse(torch.equal(sample.keep,other.keep))

    def test_odds_and_empty(self):
        with torch.no_grad():
            self.net.influence.weight.fill_(2.)
        effect=self.net.permission(self.field,self.new,self.prev)
        self.assertTrue((effect.abs()<=BOUND).all())
        vals=self.net.integrate(self.field,self.hold,self.new,self.prev)
        original=(1.-self.hold)/self.hold
        torch.testing.assert_close((1.-vals.keep)/vals.keep,original*effect.exp(),rtol=.0001,atol=1.e-5)
        silent=self.net.integrate(self.field,self.hold*0.+1.,self.new*0.,self.prev)
        self.assertTrue(torch.equal(silent.bank,self.prev))


if __name__=="__main__":
    unittest.main()
