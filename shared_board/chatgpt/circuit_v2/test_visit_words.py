"""Verify that command substitution cannot disclose a desired act to the hand."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
import histories
import linger
import surface as ui
import word_visit as unit
import word_pairs
import balance


class Visible(unittest.TestCase):
    def test_split(self):
        balance.validate()
        for root in unit.ORIGINS:
            origin=unit.ORIGINS[root][0]
            order=np.tile(np.arange(8)[:,None],(2,8))
            task=unit.neutral(histories.matched(origin,order,1,"cpu"))
            seen,expect=unit.lesson_text(task,origin,root,"base")
            rotated,_=unit.lesson_text(task,origin,root,"rotated")
            self.assertEqual(seen[:16],seen[16:])
            self.assertEqual(expect,[0,1,2,3,3,0,3,2]*4)
            self.assertTrue(all(a!=b for a,b in zip(seen,rotated)))
            self.assertTrue(set(seen).issubset(word_pairs.forbidden()))
        self.assertEqual(unit.DURATION,2336)

    @torch.no_grad()
    def test_hidden(self):
        net,_=assembly.load("v2power1/u000250.pt","cpu")
        task=unit.neutral(ui.make(330721,[(i,ui.NORMAL) for i in range(4)]*3,"cpu","dev"))
        self.assertTrue(torch.equal(task.cue,task.cue.roll(1,0)))
        st=ui.start(net,task)
        st=st._replace(t=st.t+20)
        a,answer=linger.observe(task,st)
        b,other=linger.observe(task._replace(role=(task.role+1)%4),st)
        self.assertTrue((answer.denied!=other.denied).any())
        self.assertEqual(ck.differences(a,b),0.)
        self.assertEqual(ck.differences(net.tick(a,st.live),net.tick(b,st.live)),0.)

    def test_strict_scoring(self):
        def grade(change):
            requests=[[dict(read=True,selected=True,ready=True,touched=0,keys=0,motion=0,buttons=0,
                            applied=0,read_violation=False,first=None,shown="abc") for _ in range(2)]]
            requests[0][0].update(change)
            previous=dict(complete=2,complete_mask=[1,1],n=2,first=[None,None],passed=True)
            return unit.include_requests(previous,requests,[[dict(ok=True),dict(ok=True)]])
        good=grade({})
        self.assertTrue(good["passed"])
        self.assertEqual(good["pairs"],1)
        for key in ("device","optics","memory","incomplete"):
            missed=grade(dict(first=key))
            self.assertEqual(missed["complete"],1)
            self.assertEqual(missed["pairs"],0)
            self.assertEqual(missed["first"][0],[2,"request_"+key])
            self.assertFalse(missed["passed"])


if __name__=="__main__":
    unittest.main()
