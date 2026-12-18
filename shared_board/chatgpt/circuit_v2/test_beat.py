import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import beat_world as w
from beat_cell import ARMS,Beat


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_no_shared_digit_pairs_and_different_frame_counts(self):
        assert not (set(w.pairs(False))&set(w.pairs(True)))
        self.assertEqual(len(w.pairs(False))+len(w.pairs(True)),81)
        deck=w.practice(1,2,True)
        baseline=w.practice(1,2,False)
        self.assertEqual(deck.x.shape,(32,121,8))
        self.assertTrue(torch.equal(baseline.x[:,:,1:],deck.x[:,:,1:]))
        self.assertEqual(float(baseline.x[:,:,0].norm()),0.)
        self.assertGreater(float(deck.x[:,:,0].norm()),0.)
        self.assertTrue(np.array_equal(deck.y[:,-1,3:].numpy(),baseline.y[:,-1,3:].numpy()))

    def test_perfect_scorer_and_missing_crossings(self):
        for reverse in (False,True):
            initial=None
            for k in w.SCHEDULES:
                deck=w.test(k,reverse)
                sessions=w.analyse(deck.y,deck)
                self.assertTrue(w.grades(sessions)["passed"])
                self.assertTrue(all(s["offsets"]==[0,0] for s in sessions))
                surface=[(r["digits"],r["start"],r["deadlines"],r["target"]) for r in sessions]
                if initial is None:
                    initial=surface
                self.assertEqual(initial,surface)
                failed=w.grades(w.analyse(torch.ones_like(deck.y),deck))
                self.assertEqual(failed["a_miss"],len(sessions))
                self.assertEqual(failed["b_miss"],len(sessions))
                self.assertFalse(failed["passed"])

    def test_same_parameters_past_outputs_and_exact_splits(self):
        nets=[Beat(arm,2) for arm in ARMS]
        x=w.practice(2,1,True).x[:5]
        for m in nets:
            for a,b in zip(nets[0].parameters(),m.parameters(),strict=True):
                self.assertTrue(torch.equal(a,b))
            with torch.no_grad():
                out,h=m(x)
                first,s=m(x[:,:65])
                rest,fin=m(x[:,65:],s)
                self.assertTrue(torch.allclose(out,torch.cat((first,rest),1),atol=1.e-6,rtol=0.))
                self.assertTrue(torch.allclose(h,fin,atol=1.e-6,rtol=0.))
                changed=x.clone()
                changed[:,65:,:]=1.
                self.assertTrue(torch.equal(out[:,:65],m(changed)[0][:,:65]))

    def test_nominal_gru_is_the_same_recurrence(self):
        x=w.practice(3,2,False).x[:2]
        with torch.no_grad():
            a,b=Beat("gru",3)(x),Beat("scaled",3)(x)
            self.assertTrue(torch.allclose(a[0],b[0],atol=1.e-6,rtol=0.))


if __name__=="__main__":
    unittest.main()
