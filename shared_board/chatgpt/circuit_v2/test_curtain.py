"""Synthetic step, clock, padding and reversal checks."""
import unittest
import torch
from curtain_cell import intervene,summary,attenuate
from book_cell import Rail
from book_residual import Residual


class Slower(unittest.TestCase):
    def test_retain(self):
        x=torch.tensor([0.,.25,.75,.9375,1.])
        self.assertTrue(torch.equal(attenuate(x,1.),x))
        self.assertTrue(torch.equal(attenuate(x,0.),torch.ones_like(x)))
        self.assertTrue(torch.equal(attenuate(x,.25),.75+.25*x))
        with self.assertRaises(ValueError):
            attenuate(x,-.5)

    def test_clock(self):
        y=torch.tensor([[[1.,.5],[.75,.5]],[[.25,.5],[.5,.5]]])
        h=summary(0,torch.tensor([5.,-2.]),[(y,torch.tensor([[1,1],[0,1]],dtype=torch.bool))])
        self.assertEqual([h[k] for k in ("nominal_32","ticks","preserve_10","preserve_50")],[1,3,4,3])
        self.assertAlmostEqual(h["retained_least"],.25)
        self.assertAlmostEqual(h["retained_greatest"],.75)

    def test_guard(self):
        net=Rail("small",False)
        with self.assertRaisesRegex(RuntimeError,"inside"):
            with intervene(net,.25):
                raise RuntimeError("inside")
        self.assertTrue(all("forward" not in vars(u) for u in net.layers))

    @torch.inference_mode()
    def test_exact(self):
        for net in (Rail("small",False),Residual("small")):
            tokens=torch.tensor([[1],[2],[3],[61]])
            _,s=net(tokens)
            out,end=net(tokens,s)
            with intervene(net,1.,True):
                y,z=net(tokens,s)
            self.assertTrue(torch.equal(y,out))
            self.assertTrue(all(torch.equal(a,b) for p,q in zip(z,end) for a,b in zip(p,q)))
            with intervene(net,0.):
                _,z=net(tokens,s)
            self.assertTrue(all(torch.equal(a[0],b[0]) for a,b in zip(z,s)))
            self.assertTrue(torch.equal(net(tokens,s)[0],out))
            with intervene(net,.25):
                _,z=net(tokens,s)
            expected=torch.lerp(s[0][0],end[0][0],.25)
            torch.testing.assert_close(z[0][0],expected,atol=2e-7,rtol=1e-5)
