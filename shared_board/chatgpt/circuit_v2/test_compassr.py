"""Training order, six supplied calibration figures and held layouts."""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compassr_train as train
from compassr_run import tests,previous
from compass_cell import image


class Revision(unittest.TestCase):
    def test_same_exposures(self):
        order=[train.position(k) for k in range(1,1601)]
        self.assertEqual(sorted(order),list(range(1,1601)))
        self.assertEqual(order[::4],[1+3*k for k in range(400)])
        self.assertEqual(order[3::4],list(range(1201,1601)))
        with self.assertRaises(AssertionError):
            train.position(0)

    def test_held(self):
        a,b=(train.added(k) for k in train.FRESH)
        self.assertTrue(np.array_equal(a["answer"],b["answer"]))
        self.assertTrue(np.array_equal(a["legend"][:,::-1],b["legend"]))
        self.assertTrue(np.array_equal(a["positions"],b["positions"]))
        self.assertTrue(np.array_equal(1-a["side"],b["side"]))
        self.assertTrue((np.abs(a["positions"]-train.d.BUTTONS)==[7,5]).all())
        for w in (a,b):
            cam=train.Display(w)
            cam.t=cam.horizon
            pix,where=image(cam.frame())
            self.assertTrue(np.array_equal(where.numpy(),w["positions"]))
            self.assertTrue(np.array_equal(pix[:,45:75].numpy()*255,w["marks"][:,cam.t,3:].reshape(-1,30)))

    def test_preserve(self):
        old=list(previous())
        now=list(tests())
        self.assertEqual(now[:len(old)],old)
        self.assertEqual(len(set(now)),len(old)+8)


if __name__=="__main__":
    unittest.main()
