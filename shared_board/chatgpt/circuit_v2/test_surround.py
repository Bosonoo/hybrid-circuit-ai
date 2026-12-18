"""Small colour interventions, including known failure modes. No weights."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from surround import local_pigment
from well import neighbours


class Surround(unittest.TestCase):
    def supported(self,mass,n):
        self.assertEqual(int(torch.count_nonzero(mass)),n)
        self.assertTrue(torch.all((mass==0.)|((mass-1.).abs()<1.e-6)))

    def test_two_relative_channels(self):
        base=torch.tensor([.2,.8])[:,None,None,None]
        lights=base.expand(2,3,32,32).clone()
        lights[0,0,13:20,13:20]+=.4
        lights[1,2,13:20,13:20]-=.4
        expected=torch.ones(2,1)
        self.supported(local_pigment(lights,expected),98)
        self.assertFalse(local_pigment(lights,-expected).any())
        self.assertFalse(local_pigment(lights,expected*.80).any())
        self.supported(local_pigment(lights.flip(1),-expected),98)
        self.assertFalse(local_pigment(lights.flip(1),expected).any())

    def test_still_uses_local_background(self):
        a=torch.full((2,3,32,32),.65)
        a[1]=.20
        a[:,:,14:19,14:19]=torch.tensor([.85,.20,.20])[:,None,None]
        mass=local_pigment(a,torch.ones(2,1))
        self.assertFalse(mass[0].any())
        self.supported(mass[1],25)
        # An unrelated object with that exact emitted light will be accepted.
        # Never claim a permission guarantee just because this test passes.
        self.assertTrue(mass[1,16,16])

    def test_neighbourhood_remains_required(self):
        lights=torch.full((1,3,32,32),.5)
        lights[:,0,16,16]=1.
        alone=local_pigment(lights,torch.ones(1,1))
        self.assertFalse(neighbours(alone,torch.ones(1,2)).any())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
