import unittest
import numpy as np
import ferry_cell as optical
from ferryr_run import longer
from ferryr_scores import crossing


class TestHold(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(optical.HOLD,8)
        with self.assertRaises(ValueError):
            with longer():
                self.assertEqual(optical.HOLD,24)
                raise ValueError
        self.assertEqual(optical.HOLD,8)
    def test_change(self):
        a=np.zeros((12,7),np.float32)
        a[:,6]=np.arange(12).clip(max=8)
        b=np.vstack((a,a[-1:]))
        b[:,6]=np.arange(13)
        self.assertEqual(crossing(a,b),9)
        self.assertEqual(crossing(a,a),-1)
        b[4,1]=.7
        with self.assertRaises(AssertionError):
            crossing(a,b)
    def test_early_press(self):
        a=np.zeros((12,7),np.float32)
        a[:,6]=np.arange(12).clip(max=8)
        b=a.copy()
        b[9,6]=9
        b[9,2]=.9
        with self.assertRaises(AssertionError):
            crossing(a,b)


if __name__=="__main__":
    unittest.main()
