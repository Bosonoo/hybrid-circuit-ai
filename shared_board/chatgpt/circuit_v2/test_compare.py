"""One comparison cannot confer consent. Teacher code stays in the lab."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch

import compare_school as school
from compare_voice import Comparison,contrast
from compare_hand import detects,discuss_only
from fit_consequence import phrases
from speak_light import Voice,NEURONS
from core import VOCAB


class Consequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_balanced_unseen_spectra_do_not_use_old_swatches(self):
        ids,x,t=school.comparisons(3,2,False)
        self.assertEqual(len(x),60)
        self.assertTrue(np.array_equal(3*ids+t,np.tile(np.arange(30),2)))
        self.assertTrue((np.linalg.norm(x[:,None]-school.SAMPLES,axis=2)>school.GAP).all())
        self.assertTrue(np.array_equal(t,school.target((school.SAMPLES[ids]-x) @ school.PROXY)))

    def test_camera_direction_and_similarity(self):
        self.assertEqual(school.predicted(0,3),"It would be darker. Use red?")
        self.assertEqual(school.predicted(0,8),"It would be lighter. Use red?")
        self.assertEqual(school.predicted(0,0),"About as bright. Use red?")
        self.assertEqual(school.target(np.array([-.05001,-.05,.05,.05001])).tolist(),[0,2,2,1])

    def test_zero_line_does_not_match(self):
        v=torch.eye(3)
        rows=torch.cat([v[:2],0.*v[:2]])
        x=torch.cat([v,0.*v[:1]])
        self.assertEqual(detects(x,rows).flatten().tolist(),[True,True,False,False])

    def test_question_cannot_be_an_answer(self):
        active=torch.tensor([[True],[False]])
        off=torch.zeros_like(active)
        on=~off
        q,y,n,r=discuss_only(active,off,on,on,on)
        self.assertTrue(torch.equal(q,active))
        for x in (y,n,r):
            self.assertTrue(torch.equal(x,~active))

    def test_no_change_to_first_connection_before_training(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(400)
            c,v=Comparison(),Voice()
            c.receive(v)
            state,rgb,prior,role,key=[torch.randn(6,n) for n in (NEURONS,3,3,2,VOCAB)]
            delta=contrast(rgb,prior,torch.ones(6,1))
            out=c(state,role,rgb,key,delta)
            earlier=v(state,role,rgb,key)
            torch.testing.assert_close(out,earlier,rtol=2.e-6,atol=2.e-6)
            self.assertEqual(int(contrast(rgb,prior,torch.zeros(6,1)).count_nonzero()),0)
            torch.testing.assert_close(c.outlet(out),v.outlet(earlier),rtol=2.e-6,atol=2.e-6)

    def test_red_door_question_is_withheld(self):
        learned,remaining=({s for s,*_ in phrases(x)} for x in (False,True))
        self.assertEqual((len(learned),len(remaining)),(30,10))
        self.assertTrue(learned.isdisjoint(remaining))
        self.assertIn("What would a red door look like?",remaining)
        self.assertIn("What would an orange gate look like?",learned)


if __name__=="__main__":
    unittest.main()
