"""Check shared parameters, failures and endpoints before using a trained body."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from autographr import update


class Tests(unittest.TestCase):
    def setUp(self):
        self.a=torch.nn.Linear(3,2,bias=False)
        self.b=torch.nn.Linear(3,2,bias=False)
        for net,value in ((self.a,-2.),(self.b,4.)):
            net.requires_grad_(False)
            net.weight.fill_(value)
            net.extra=net.weight
            net.register_buffer("constant",torch.tensor([2]))
    def test_shared(self):
        self.assertEqual(update(self.a,self.b),(6,6))
        self.assertTrue((self.a.weight==1).all() and (self.a.extra==1).all())
        self.assertTrue((self.b.weight==4).all())
    def test_dtype(self):
        with self.assertRaises(AssertionError):
            update(self.a,self.b.double())
    def test_no_alias(self):
        with self.assertRaises(AssertionError):
            update(self.a,self.a)


if __name__=="__main__":
    unittest.main()
