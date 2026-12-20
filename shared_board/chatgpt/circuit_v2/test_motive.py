"""Integrity tests independent of the new locked screens and actual outcomes."""
from unittest import TestCase
from collections import Counter
import torch
from motive_cases import lock,course,exam
from motive_cell import Goal,LIGHT
from motive_train import LOCK,order,N,UPDATES,BS


class MotiveChecks(TestCase):
    def test_split(self):
        self.assertEqual(LOCK,lock())
        self.assertEqual(Counter(r["intent"] for r in exam()),{k:48 for k in range(4)})
        data=list(course(1,"balanced"))
        for k in range(4):
            self.assertEqual(Counter(d["side"] for d in data if d["intent"]==k),{-1:96,0:144,1:144})

    def test_order(self):
        for i in range(1,4):
            self.assertEqual(tuple(order(i).shape),(UPDATES,BS))
            for x in order(i).reshape(-1,N):
                self.assertTrue(torch.equal(x.sort().values,torch.arange(N)))

    def test_quiet_and_stream(self):
        torch.manual_seed(83)
        goal=Goal()
        x=torch.randn(8,10,LIGHT)
        mask=torch.rand(8,10)>.25
        extra=x.clone()
        extra[~mask]=-400.
        for method in ("spread","select"):
            a=goal(x,mask,method)
            self.assertTrue(torch.equal(a,goal(extra,mask,method)))
            steps=[goal.charge(x[:,i:i+1],mask[:,i:i+1]) for i in range(10)]
            packed=tuple(sum(v) for v in zip(*steps))
            torch.testing.assert_close(a,goal.read(packed,method))
        self.assertFalse(torch.allclose(goal(x,mask,"select"),goal(x,mask,"spread")))

    def test_equal_rates(self):
        g=Goal()
        with torch.no_grad():
            g.rates.weight.zero_()
        x=torch.randn(2,5,LIGHT)
        m=torch.tensor([[1,0,1,1,1],[1,0,0,0,0]],dtype=torch.bool)
        torch.testing.assert_close(g(x,m,"select"),g(x,m,"spread"))
