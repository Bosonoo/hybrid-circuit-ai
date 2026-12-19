import unittest
import torch
from compare_voice import contrast
from axis_voice import Axis
from fit_axis import AxisRival


class TestAxis(unittest.TestCase):
    def test_same_quiet(self):
        for model in (Axis(),AxisRival()):
            code=torch.rand(9,3)
            quiet=contrast(code,torch.zeros_like(code),torch.zeros(9,1))
            self.assertTrue(torch.equal(quiet,model.pulse(quiet)))
            tie=contrast(code,code,torch.ones(9,1))
            self.assertTrue(torch.equal(tie,model.pulse(tie)))

    def test_symmetry_and_gradients(self):
        for model in (Axis(),AxisRival()):
            code=torch.tensor([[.1,.2,.23],[.27,.19,.24]])
            prev=torch.full_like(code,.2)
            q=torch.ones(2,1)
            a,b=[model.pulse(contrast(u,v,q)) for u,v in ((code,prev),(prev,code))]
            self.assertTrue(torch.equal(a,b[:,[0,2,1,3]]))
            self.assertTrue(torch.equal(a[:,3],a[:,1]+a[:,2]))
            self.assertTrue(torch.all(a[:,3]<3.))
            a[:,3].sum().backward()
            self.assertTrue(torch.all(model.axis.grad.abs()>0.))
            self.assertAlmostEqual(1.,float(model.unit().detach().sum()),6)
