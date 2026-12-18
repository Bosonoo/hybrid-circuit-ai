"""Test contact inhibition without any screen-derived answer or hidden path."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from arrival_replay import estimate
import arrive
from arrive import D,LENGTH
from fit_arrive import examples
from steady import regulate
from house import BANDS


class Reaches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_separate_label_families(self):
        for seed in (1,2,3):
            training=examples(seed,False)
            test=examples(seed,True)
            self.assertEqual((len(training),len(test)),(144,4))
            a={(i,j) for _,i,j in training}
            b={(i,j) for _,i,j in test}
            self.assertFalse(a&b)
            self.assertEqual(len(a|b),16)
            self.assertFalse({q[0] for q in training}&{q[0] for q in test})

    def test_identical_oscillator_as_original_diagnostic(self):
        g=torch.Generator().manual_seed(74)
        z=torch.rand((31,D+6),generator=g)
        f=torch.randn((31,LENGTH*4),generator=g)
        net=SimpleNamespace(spectrum=torch.arange(1,BANDS+1)*2.*torch.pi,
                         interval=[4.,11.52],form=lambda t:t)
        live=SimpleNamespace(slow=z,arm=SimpleNamespace(features=f))
        off=arrive.offset(net,live)
        self.assertTrue(torch.equal(estimate(net,live)[:,3],off.norm(dim=1)))
        z[:,D+3:D+5]+=off
        self.assertTrue(torch.all(arrive.offset(net,live).norm(dim=1)<1.e-5))

    def test_relative_rotation_and_gradient(self):
        e=torch.tensor([[0.,1.],[.2,1.5],[2.2,0.]],requires_grad=True)
        k=torch.tensor([18.,-12.])
        p=arrive.confidence(e,k)
        self.assertTrue(torch.equal(p,arrive.confidence(-e.flip(1),k)))
        self.assertTrue((p[1:]<p[:-1]).all())
        p.sum().backward()
        self.assertTrue(torch.isfinite(e.grad).all() and (e.grad.norm(dim=1)>0).all())

    def test_neither_new_device_commands_nor_delayed_lift(self):
        b=torch.tensor([[0.,0.,0.],[1.,0.,1.],[0.,1.,0.],[0.,0.,0.],[1.,1.,0.]])
        pressed=torch.tensor([[.7,.9,.1],[.7,.8,.2],[.9,.6,.3],[.8,.9,.4],[.1,.1,.5]])
        selected=torch.tensor([True,True,True,False,True])[:,None]
        contact=regulate(b,pressed,torch.full((5,1),.2),selected)
        self.assertTrue((contact<=pressed).all())
        self.assertTrue(torch.equal(contact[:,2],pressed[:,2]))
        self.assertTrue(torch.equal(contact[3:],pressed[3:]))
        self.assertTrue(torch.equal(contact[b>.5],pressed[b>.5]))
        self.assertAlmostEqual(float(contact[1,1]),.16,places=6)
        self.assertAlmostEqual(float(contact[2,0]),.18,places=6)


if __name__=="__main__":
    unittest.main()
