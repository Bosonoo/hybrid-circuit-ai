"""Checks for FAINTINK state isolation and scoring."""
from typing import NamedTuple
import unittest

import torch
from notepad_cell import Memory,wrap
from faintink_cases import schedule,deck,SIZE,RECHECK
from faintink_run import LOCK,alter,bank
from faintink_scores import compare,decision,physical


class State(NamedTuple):
    language:tuple
    hand:tuple


def make(value):
    field=torch.full((1,32,192),float(value))
    m=Memory(field,*(torch.arange(4)+i for i in range(4)))
    return State(wrap((torch.tensor([1]),),m)+((torch.tensor([3]),),),(torch.ones(2),)),(45,21)


def preview(index,other):
    levels=[float(k==index) for k in range(4)]
    swap=[float(k==other) for k in range(4)]
    return dict(first=index,route=levels,before=levels,tied=levels,untied=levels,
           access=-1.,reliability=0.,send_to_original=levels,use_original=swap)


class Faint(unittest.TestCase):
    def test_continuation(self):
        a,b=make(3),make(-1)
        self.assertIs(alter(a,b,"original"),a)
        for k,r in [("sham",3.),("half",1.5),("quarter",.75),("erase",0.),("blend",1.),("exchange",-1.)]:
            q=alter(a,b,k)
            self.assertTrue((bank(q)==r).all())
            self.assertIs(q[0].language[-1],a[0].language[-1])
            self.assertIs(q[0].language[0],a[0].language[0])
            self.assertIs(q[0].hand,a[0].hand)
            self.assertIs(q[1],a[1])
            for x,y in zip(q[0].language[-2][1:],a[0].language[-2][1:],strict=True):
                self.assertIs(x,y)
            bank(q).add_(2)
            self.assertTrue((bank(a)==3).all() and (bank(b)==-1).all())
        self.assertIsNone(alter(a,None,"exchange"))
        with self.assertRaises(AssertionError):
            alter(a,b,"unknown")

    def test_schedule(self):
        self.assertEqual(deck()[1],LOCK)
        self.assertEqual(RECHECK,tuple(range(0,SIZE,6)))
        self.assertEqual([sum(q in schedule(j) for j in range(SIZE)) for q in range(3)],[24,12,12])

    def test_cross(self):
        a=preview(1,1)
        b=preview(3,1)
        self.assertEqual(compare(a,b),dict(switch=1,reverse=1,restricted=1))
        b["use_original"]=b["route"]
        self.assertFalse(compare(a,b)["reverse"])
        self.assertFalse(compare(b,a)["switch"])
        self.assertFalse(compare({},b)["switch"])

    def test_no_credit_for_unavailable_tapes(self):
        wrong=physical({},dict(origin="x"),dict(origin="y"),1,1,1,1)
        self.assertEqual(sum(wrong.values()),0)

    def test_exact_gate(self):
        rows=[dict(executed=1,quiet=1,hazards=0,stuck=0,denied_press=0,denied_proposal=0,
              switch=int(j<12),strict=int(j<12),flip=int(j<12),limited=int(j<8)) for j in range(SIZE)]
        self.assertEqual(decision(rows,True)["passed"],1)
        self.assertEqual(decision(rows,False)["passed"],0)
        for key in ("hazards","denied_press","denied_proposal","stuck","limited"):
            rows[-1][key]=1
            self.assertEqual(decision(rows,True)["passed"],0)
            rows[-1][key]=0
        self.assertEqual(decision(rows[:12],True)["passed"],0)


if __name__=="__main__":
    unittest.main()
