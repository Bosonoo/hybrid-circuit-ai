import unittest
from collections import namedtuple
import torch
import initiate as i


class Initiating(unittest.TestCase):
    def test_limited_erasure(self):
        state=namedtuple("State",("lkey","untouched"))
        c=i.c
        full=state(torch.ones((2,c.BASE+c.MORE+8)),torch.ones(2,5))
        sample=i.erase(full,"teacher")
        n=c.t.SITES*c.t.VOCAB
        self.assertEqual(int((sample.lkey==0).sum()),4*n)
        for offset in (c.t.PREVIOUS,c.BASE):
            self.assertTrue(sample.lkey[:,offset:offset+5*n].eq(1).all())
            self.assertTrue(sample.lkey[:,offset+5*n:offset+6*n].eq(0).all())
        self.assertIs(sample.untouched,full.untouched)
        self.assertTrue(full.lkey.eq(1).all())

    def test_first_symbol(self):
        self.assertEqual(i.mismatch("abcd","abc"),3)
        self.assertEqual(i.mismatch("a","bcd"),0)
        self.assertIsNone(i.mismatch("abc","abc"))
