import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from seam import reference,Seam,Hinge
from compare_hand import Compare
from fourth_line import Open
from arrive import confidence
from rejoin import integrate
from steady import regulate


class Recovery(unittest.TestCase):
    def test_both_conditions_required(self):
        a=torch.arange(10,dtype=torch.float32).reshape(5,2)
        z=torch.tensor([[0.,12.,0.,2.],[1.,12.,0.,2.],[0.,12.,0.,2.],[1.,12.,0.,2.],[1.,0.,1.,1.]])
        held=torch.tensor([[0.],[0.],[1.],[1.],[1.]])
        errors=reference(a,z,held)
        self.assertTrue(torch.equal(errors[:3],a[:3]))
        self.assertTrue(torch.equal(errors[3:],z[3:,1:3]))

    def test_gradients_to_current_goal_only(self):
        p=torch.randn(2,2,requires_grad=True)
        s=torch.tensor([[1.,-.5,1.,0.],[0.,3.,2.,0.]],requires_grad=True)
        reference(p,s,torch.ones(2,1)).sum().backward()
        self.assertTrue(torch.equal(p.grad,torch.tensor([[0.,0.],[1.,1.]])))
        self.assertTrue(torch.equal(s.grad,torch.tensor([[0.,1.,1.,0.],[0.,0.,0.,0.]])))

    def test_must_actually_return_and_may_always_lift(self):
        pause=torch.tensor([[1.,0.,0.,0.]])
        yes=torch.ones(1,1,dtype=torch.bool)
        away=integrate(pause,torch.tensor([[4.,0.]]),~yes,~yes)
        back=integrate(away,torch.tensor([[-4.,0.]]),~yes,~yes)
        nominal=torch.tensor([[2.,0.]])
        coeff=torch.tensor([15.,-10.])
        def ceiling(st):
            return confidence(reference(nominal,st,yes),coeff)
        self.assertLess(ceiling(away).item(),.01)
        self.assertGreater(ceiling(back).item(),.99)
        off=torch.zeros(1,5)
        self.assertTrue(torch.equal(off,regulate(torch.ones(1,3),off,ceiling(back),yes)))
        closed=integrate(back,torch.zeros(1,2),~yes,yes)
        self.assertTrue(torch.equal(reference(nominal,closed,yes),nominal))

    def test_inheritance(self):
        self.assertTrue(issubclass(Seam,Compare))
        self.assertTrue(issubclass(Hinge,Open))
        self.assertIs(Seam.tick,Compare.tick)
        self.assertIs(Hinge.tick,Open.tick)


if __name__=="__main__":
    unittest.main()
