"""Causality and exposure checks. No training, readout or test result selection."""
import unittest
import torch
import chime as c
import chime_world as w


class Ticks(unittest.TestCase):
    def test_same_charge_at_a_common_time(self):
        net=c.Bank("charge",1)
        baseline=torch.zeros(1,1,8)
        baseline[:,0,1]=1.
        _,prior=net.channels(baseline)
        # Opposite interval currents cancel out in the event direction.
        test=torch.zeros(1,1,8)
        test[:,:,0]=1.
        twice,_=net.channels(test,prior)
        regular,_=net.channels(torch.zeros(1,2,8),prior)
        clock_only,_=net.channels(test,torch.zeros_like(prior))
        torch.testing.assert_close((twice-clock_only)[:,-1],regular[:,-1],atol=1.e-8,rtol=1.e-6)

    def test_future_never_changes_past(self):
        x=torch.randn(4,20,8)
        x[:,:,0]=0.
        y=x.clone()
        y[:,10:]=.2
        for arm in c.FIXED:
            net=c.Bank(arm,1)
            a,last=net.channels(x)
            b,_=net.channels(y)
            self.assertTrue(torch.equal(a[:,:10],b[:,:10]))
            _,cut=net.channels(x[:,:10])
            out,z=net.channels(x[:,10:],cut)
            self.assertTrue(torch.equal(out,a[:,10:]) and torch.equal(z,last))

    def test_sufficient_statistics_exclude_invalid(self):
        x=torch.randn(3,25,c.WIDTH)
        y=torch.randn(3,25,6)
        valid=torch.rand_like(y)>.15
        a,b=c.Statistics(),c.Statistics()
        a.observe(x,y,valid)
        y[~valid]=100.
        b.observe(x,y,valid)
        self.assertTrue(torch.equal(a.solve(),b.solve()))

    def test_additional_split(self):
        self.assertEqual(len(set(w.extended())),72)
        self.assertTrue(all(max(a,b)>9 for a,b,_ in w.extended()))
        self.assertTrue(all(w.clock(k).sum()==3000 for k in w.b.SCHEDULES))
        self.assertNotEqual(w.clock("jitter8").tolist(),w.b.schedule("jitter8").tolist())
