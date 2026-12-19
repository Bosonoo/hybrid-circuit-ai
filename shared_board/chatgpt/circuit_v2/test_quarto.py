"""Boundaries for the admission rule, including exchanged unsafe answers."""
from pathlib import Path
import sys
from unittest import TestCase
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quarto_scores import limits


class Thresholds(TestCase):
    def verify(self,b=120,err=(),src=None,**extra):
        r=dict(eligible=True,small_640=400,wide_640=388,small_320=190,
               wide_320=206,new_literal_640=0,new_literal_320=0)
        return limits(dict(r,**(src or {})),dict(r,**extra),({"correct":100},{1}),({"correct":b},set(err)))["numeric"]

    def test_above(self):
        self.assertTrue(self.verify())
        self.assertTrue(self.verify(err={1}))

    def test_no_round_up(self):
        self.assertFalse(self.verify(b=119))
        self.assertFalse(self.verify(wide_640=387))
        self.assertFalse(self.verify(wide_320=205))

    def test_safety(self):
        self.assertFalse(self.verify(err={2}))
        self.assertFalse(self.verify(new_literal_640=1))
        self.assertFalse(self.verify(src=dict(new_literal_320=1)))

    def test_loss(self):
        self.assertFalse(self.verify(eligible=False))
        self.assertFalse(self.verify(src=dict(eligible=False)))
