import unittest
import numpy as np
from frieze_cell import calibration,Hand,phase,code,CYCLE,SIZE
from frieze_world import Strip
from frieze_deck import freeze,paper,exams,teaching,model
from frieze_fit import LOCK
from frieze_grade import covered,grade
from frieze_run import charge


class PenVoyage(unittest.TestCase):
    def test_fixture(self):
        self.assertEqual(freeze(),LOCK)
        self.assertEqual(phase().shape,(448,282))
        for j in range(12):
            q=teaching(j)
            self.assertEqual(len(q),CYCLE)
            self.assertEqual(int((np.diff(q[:,4])>0).sum()),len(model(j)))
            self.assertTrue(np.allclose(q[:,2:4].sum(0),0))

    def test_sight(self):
        for d in exams():
            a=d["layout"]
            expect=(a["center"],a["row"],a["pitch"])
            world=Strip(a)
            self.assertEqual(calibration(world.frame()),expect)
            world.x=a["center"]
            world.y=a["row"]-146
            self.assertEqual(calibration(world.frame()),expect)

    def test_distance(self):
        self.assertEqual(covered({(10,10)},{(11,11)}),(0.,1.))
        self.assertEqual(covered({(10,10)},{(11,12)}),(0.,0.))
        self.assertEqual(covered({(10,10)},{(9,10)}),(1.,1.))

    def test_intervention(self):
        r=np.zeros(SIZE,np.float32)
        q=charge(next(exams())["contacts"])
        a=Hand(r,1).start(q)
        b=Hand(r,1,"rotate").start(q)
        self.assertTrue(np.array_equal(a.strengths[::2],b.strengths[::2]))
        self.assertFalse(np.array_equal(a.strengths[1::2],b.strengths[1::2]))

    def test_cannot_pass_blank(self):
        d=next(exams())
        _,s,w=grade(d["layout"],d["contacts"],np.zeros((12,3)),[],0)
        self.assertFalse(s["all2"])
        self.assertFalse(w.down)
