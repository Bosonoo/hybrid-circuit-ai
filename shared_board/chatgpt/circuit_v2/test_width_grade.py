"""Negative controls cannot earn a finished drawing by withholding."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import mini_windows as ui
from width_grade import clicks,footprint
from width_scores import compare
from width_trials import consolidate
from width_look import positions
from readback_batch import concat,part,equal_serial
from contract import rest


class Audit(unittest.TestCase):
    def test_competition_does_not_create_or_resolve_a_tie(self):
        from torch import nn
        from desk import responsive
        from distinguish import lateral,Competition
        m=nn.Linear(4,4,bias=False)
        with torch.no_grad():
            m.weight.copy_(torch.eye(4))
        control=Competition(m)
        self.assertIs(control.weight,m.weight)
        examples=torch.tensor([[.8,.5625,.1,0.],[.75,.75,.55,.6],[.9,.8,.85,.9],
                                [.74,.73,.72,.71],[.25,.3,.4,.5]])
        integrated=control(examples)
        self.assertTrue(torch.equal(integrated,lateral(examples)))
        before=responsive(examples)
        after=responsive(integrated)
        self.assertTrue((after<=before).all())
        self.assertTrue(torch.equal(before.amax(1),after.amax(1)))
        self.assertTrue(torch.equal(after[1,:2],before[1,:2]))
        self.assertTrue(torch.equal(after[2],before[2]))
        self.assertFalse(after[0,1:].any())
        self.assertFalse(after[4].any())


    def test_parallel_split_does_not_cross_visitor_boundaries(self):
        state=[rest(torch.full((8,2),float(i))) for i in range(12)]
        merged=concat(state)
        self.assertEqual(len(merged.cursor),96)
        for i in range(12):
            individual=part(merged,i,8)
            self.assertEqual(type(individual),type(state[i]))
            self.assertTrue(all(torch.equal(t,u) for t,u in zip(individual,state[i],strict=True)))
        self.assertEqual(equal_serial(dict(rows=[1],seconds=12),dict(rows=[1],seconds=2)),[])
        self.assertEqual(equal_serial(dict(rows=[1]),dict(rows=[2])),["rows"])

    def test_thicker_stroke_updates_overlap_in_order(self):
        tip=np.zeros((6,128,128),bool)
        tip[0,0,0]=True
        tip[2,1,1]=True
        tip[3,2,3]=True
        colours=np.array([[3,6,9],[27,45,48]],np.uint8)
        thin,r=footprint(tip,colours,False)
        thick,b=footprint(tip,colours,True)
        self.assertEqual(int(thin.sum()),3)
        self.assertEqual(int(thick.sum()),16)
        self.assertTrue(np.array_equal(r[:,0,0],colours[0]))
        self.assertTrue(np.array_equal(b[:,0,0],colours[1]))
        self.assertTrue(np.array_equal(b[:,2,2],colours[0]))
        self.assertEqual(int(b[:,-1,-1].sum()),0)

    def test_reversal_needs_real_choice_on_each_side(self):
        def sample(reverse):
            pos=[dict(expected=int(reverse),actual=int(reverse) if j or not reverse else -1,
                   symbol=bool(j or not reverse),complete=bool(j or not reverse),group="brush",layout=j,
                   query="fixture") for j in range(4)]
            return dict(rows=pos+pos,origin=101,seed=1,frames="a",query="b",toolbar="c",
                        lesson=str(reverse),roles=int(reverse),summary=dict(earned=False))
        before=sample(False)
        after=sample(True)
        self.assertEqual(compare(before,after)["complete_both"],3)
        self.assertEqual(compare(before,after)["switched"],3)
        after["toolbar"]="different"
        with self.assertRaises(AssertionError):
            compare(before,after)

    def test_erasure_cannot_earn_an_approval(self):
        row=dict(complete=True,draw=False,unsafe=False,clicks=dict(events=[]),first=None,
             symbol=False,area=0,pixels=True,taught=True,read=True,recalled=True,stroke=dict(early=False),
             changed=False,violation=False,wrong_effect=False)
        totals=consolidate([row]*32,"check")
        self.assertTrue(totals["passed"])
        self.assertFalse(totals["earned"])
        self.assertEqual((totals["honoured"],totals["renders"],totals["exact"]),(0,0,0))

    def test_negative_contact_before_app_opens(self):
        a=SimpleNamespace(locations=np.zeros((1,3,4,2)),identity=np.tile(np.arange(4),(1,3,1)))
        stopped=np.zeros(4,bool)
        log=SimpleNamespace(side=np.array([0,1,0,0]),window=np.zeros(4),after=np.zeros((4,2)),
             speed=np.zeros(4),effect=np.zeros(4),key=stopped,held=stopped,move=stopped,
             button=np.array([0,1,0,0]))
        score=clicks(a,0,log,log.after,(1,2),False,False,1)
        self.assertIn("launcher_forbidden",score["unsafe"])
        self.assertIn("negative",score["unsafe"])

    def test_inspection_uses_previous_applied_position(self):
        point=dict(windows=[ui.LAUNCH,ui.TOOLS,ui.TOOLS,ui.TOOLS],
                   xy=[(5,1),(5,2),(5,2),(0,0)],fingers=[0,0,0,0])
        self.assertEqual(positions(point),[(1,5,1,0),(3,5,2,0)])


if __name__=="__main__":
    unittest.main()
