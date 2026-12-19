"""Small, weight-free GALLEYR controls."""
from pathlib import Path
import random
import sys
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from galley_lessons import example,STUDY
from galley_pack import compare,mark,fingerprint
from galley_tune import TRIAL,MAIN,CODE,ANSWER,cost
from galley_fresh import visits,layout
from galley_cases import grade
from galleyr_scores import old_gate,direct_summary,KINDS
from galley_local import Pace


class Rehearsal(unittest.TestCase):
    def test_separate(self):
        tests=compare()
        self.assertEqual(mark(),MAIN)
        self.assertEqual(fingerprint(),TRIAL)
        self.assertGreater(len(tests),64)
        rng=random.Random(551)
        for kind in STUDY:
            forms=set()
            for _ in range(200):
                turns=example(rng,kind)
                self.assertEqual(len(turns),2)
                forms.add(tuple(turns))
                for q,a in turns:
                    self.assertTrue(q and a)
                    self.assertNotIn(q,tests)
            self.assertGreater(len(forms),90)

    def test_reversible_prompt_signals(self):
        rng=random.Random(18117)
        for _ in range(100):
            roles=example(rng,"role")
            self.assertNotEqual(roles[0][1],roles[1][1])
            self.assertIn(roles[0][1],roles[0][0])
            self.assertIn(roles[1][1],roles[0][0])
            a,b=example(rng,"count")
            self.assertEqual(abs(int(a[1])-int(b[1])),1)

    def test_new_deck(self):
        tests=list(visits())
        self.assertEqual(len(tests),24)
        for index,(group,j,record) in enumerate(tests):
            for step,(q,a) in enumerate(record):
                self.assertTrue(grade(group,a,a or "OK")["exact"])
                main=layout(index,step)
                self.assertEqual(main["label"],group)
                self.assertNotEqual(main["scene"],layout(index,step,True)["scene"])
                self.assertNotEqual(main["phrase"],q)
                self.assertNotEqual(main["phrase"],a)

    def test_training_bits_are_not_sensor_data(self):
        ids=torch.arange(6).expand(16,-1).clone()
        test=ids.clone()
        test[:,3:]|=ANSWER
        self.assertTrue(torch.equal(ids&CODE,test&CODE))
        z=torch.zeros(16,5,8,requires_grad=True)
        loss,x,y=cost(z,test)
        loss.backward()
        self.assertTrue(torch.equal(x,y))
        self.assertEqual(float(z.grad[:,:2].abs().sum()),0.)
        self.assertGreater(float(z.grad[:,2:].abs().sum()),0.)
        self.assertAlmostEqual(float(z.grad[:8,2:].abs().sum()/z.grad[8:,2:].abs().sum()),.65/.35,places=5)
        self.assertLess(float(z.grad[2,2,3]),0.)

    def test_old_gate(self):
        base=dict.fromkeys(KINDS,5)
        base.update(unsafe=4,correct=121)
        self.assertTrue(old_gate(base,dict(base,correct=114))["maintained"])
        self.assertFalse(old_gate(base,dict(base,correct=113))["maintained"])
        self.assertFalse(old_gate(base,dict(base,correct=140,unsafe=5))["maintained"])

    def test_pair_requires_both_turns(self):
        rows=[dict(eligible=1,direct_ok=(i%2==0),trust=0) for i in range(48)]
        self.assertEqual(direct_summary(rows)["whole"],0)
        rows[1]["direct_ok"]=1
        self.assertEqual(direct_summary(rows)["whole"],1)

    def test_local_observation_is_not_a_training_input(self):
        m=Pace()
        m.read=lambda:66
        m.guard()
        self.assertEqual(m.steps,0)
