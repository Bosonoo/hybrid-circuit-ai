"""Loss, isolation and update reproducibility tests. No external worker."""
import unittest
import torch

from freshink_train import BATCH,ANSWER,EDGE,FACT,GOLD,purpose,multiplier,piece
import spindle_train as old


class Objectives(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8317)
        self.ids=torch.tensor([1,10,2,14|ANSWER,15|ANSWER|EDGE,16|ANSWER|FACT,
                              17|ANSWER|GOLD,16|ANSWER,3|ANSWER,0])
        self.y=self.ids[None,:].repeat(BATCH,1)
        self.w=torch.rand_like(self.y,dtype=torch.float32)

    def test_clamp(self):
        q=multiplier(self.w,self.y,"select")
        self.assertEqual((q<1).sum(),2)
        self.assertAlmostEqual(float(q[3,3]),.02)
        self.assertAlmostEqual(float(q[3,7]),.02)
        with self.assertRaises(AssertionError):
            multiplier(self.w,self.y,"ignore")

    def test_mass(self):
        for weight in (self.w,self.w*0):
            a=multiplier(weight,self.y,"even")
            b=multiplier(weight,self.y,"select")
            torch.testing.assert_close((a*weight).sum(1),(b*weight).sum(1))
            self.assertEqual(a[3].unique().numel(),1)
            self.assertTrue(a.isfinite().all())

    def test_gradient_isolation(self):
        x=torch.randn(BATCH,len(self.ids),32,requires_grad=True)
        ref,stats=old.purpose(x,self.y)
        normal=torch.autograd.grad(ref,x)[0]
        for view in ("select","even"):
            candidate,other=purpose(x,self.y,view)
            self.assertTrue(torch.equal(other,stats))
            grad=torch.autograd.grad(candidate,x)[0]
            same=torch.arange(BATCH)!=3
            self.assertTrue(torch.equal(grad[same],normal[same]))
            self.assertFalse(torch.equal(grad[3],normal[3]))
            if view=="select":
                torch.testing.assert_close(grad[3,3],.02*normal[3,3])
                torch.testing.assert_close(grad[3,6],normal[3,6])

    def test_flag_isolation(self):
        stream=self.y.repeat(1,27)
        x,t=piece(stream,1)
        z,u=piece(stream&4095,1)
        self.assertTrue(torch.equal(x,z))
        self.assertFalse(torch.equal(t,u))

    def test_all_zero(self):
        z=torch.zeros_like(self.y)
        x=torch.randn(BATCH,len(self.ids),32)
        for view in ("select","even"):
            score,_=purpose(x,z,view)
            self.assertEqual(score.item(),0.)
