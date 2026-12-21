import unittest
from typing import NamedTuple
import torch
from notepad_cell import Memory,wrap,split
from telltale_run import alter,equivalent
from telltale_scores import paired,decide,rates


class Page(NamedTuple):
    language:tuple
    hand:int


def fixture(j):
    m=Memory(torch.full((1,32,192),j),torch.tensor(j),torch.tensor(j),
             torch.tensor(j),torch.full((1,96),j))
    return Page(wrap((torch.tensor(j),),m),j)


class TestTelltale(unittest.TestCase):
    def test_swaps(self):
        for k in ("parent","bank","recent","zero","sham"):
            h,other=fixture(1),fixture(2)
            changed=alter(h,other,k)
            self.assertEqual(changed.hand,1)
            a,s=split(changed.language)
            self.assertEqual(int(a[0]),2 if k=="parent" else 1)
            self.assertTrue(bool((s.recent==(2 if k=="recent" else 1)).all()))
            self.assertTrue(bool((s.bank=={"bank":2,"zero":0}.get(k,1)).all()))
            self.assertEqual(int(s.read+s.speech+s.index),3)
            self.assertTrue(bool((split(h.language)[1].bank==1).all()))

    def test_equivalence(self):
        a=dict(menu=[1.,0.,0.,0.],route=0)
        b=dict(menu=[.99,.01,0.,0.],route=0)
        self.assertAlmostEqual(equivalent(a,b,"parent"),.01)
        for k in ("bank","sham","zero"):
            with self.assertRaises(AssertionError):
                equivalent(a,b,k)

    def test_reverse(self):
        a,b=dict(route=3),dict(route=0)
        p=dict(own=a,changed=b)
        q=dict(own=dict(changed_parent=a,changed_bank=a,changed_recent=b),
               changed=dict(own_parent=a,own_bank=b,own_recent=a))
        self.assertEqual(paired(p,q,"own","changed"),dict(ready=1,parent=0,bank=0,recent=1))
        self.assertEqual(paired(dict(p,own=b),q,"own","changed")["recent"],0)

    def test_opposites(self):
        a=dict(right=1,answer="a",route=3,ended=1)
        b=dict(right=0,answer="a",route=3,ended=0)
        self.assertEqual(rates(a,b),dict(move=0,different=1,gain=0,loss=1))
        self.assertEqual(rates(b,a)["gain"],1)

    def test_marks(self):
        a=dict(ready=12,recent=9,bank=0,parent=6)
        self.assertEqual(decide(a)["passed"],1)
        self.assertEqual(decide(dict(a,ready=11))["passed"],0)
        self.assertEqual(decide(dict(a,parent=7))["passed"],0)
