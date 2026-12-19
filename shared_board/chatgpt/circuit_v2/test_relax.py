import unittest
import torch
import contract
from fit_relax import estimate
from relax import coupling,release


class Shift(unittest.TestCase):
    def test_releasable(self):
        n=4
        a=torch.zeros(n,198)
        a[:,192:194]=4.*torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        old=torch.ones(n,contract.K+5)
        target=old.clone()
        idx=contract.K+1
        gain=estimate(old[:,idx])
        target[-1,idx]-=gain
        got=release(old,a,gain)
        self.assertTrue(torch.equal(got,target))
        self.assertAlmostEqual(float(got[-1,idx].sigmoid()),.1,6)
        self.assertTrue(torch.equal(old,release(old,a,0.)))
        self.assertTrue(torch.equal(coupling(a),torch.tensor([0.,0.,0.,1.])))

    def test_bounded(self):
        self.assertEqual(estimate(torch.tensor([-8.])),0.)
        self.assertEqual(estimate(torch.tensor([30.])),12.)
        with self.assertRaises(AssertionError):
            estimate(torch.tensor([float("nan")]))
