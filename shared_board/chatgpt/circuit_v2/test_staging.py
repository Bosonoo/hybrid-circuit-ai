import unittest
import torch
from staging_scores import choice
from pinned_graph import bits


class TransferChecks(unittest.TestCase):
    def test_bytes(self):
        a=torch.tensor([0.,2.,1.])
        b=torch.tensor([-0.,2.,1.])
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(bits((a,a,b),(b,a,b)).tolist(),[False,True,True])
        self.assertTrue(bool(bits(a[1:2],a[1:2]).all()))
        self.assertTrue(bool(bits(a[1::3],a[1:2]).all()))
        self.assertTrue(bool(bits(a[:0],b[:0]).all()))
        self.assertTrue(bool(bits(torch.tensor(True),torch.tensor(True)).all()))
        with self.assertRaises(AssertionError):
            bits(a[0],a[:1])

    def test_opposed(self):
        a=[10.,10.]
        b=[9.,9.]
        self.assertTrue(choice([(a,b)]*3)["selected"])
        self.assertFalse(choice([(a,b)]*2+[(a,[10.3,10.3])])["selected"])
        self.assertFalse(choice([(a,[9.6,9.6])]*3)["selected"])
