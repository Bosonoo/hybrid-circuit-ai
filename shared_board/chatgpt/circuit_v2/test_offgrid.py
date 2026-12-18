"""Clock and first-contact checks using constructed signals only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import numpy as np
import torch
import offgrid as o


class GridChecks(unittest.TestCase):
    def test_intervals(self):
        for clock,bounds in zip(o.CLOCKS,((10,10),(20,20),(25,25),(7,33),(10,50)),strict=True):
            dt=o.timeline(55,clock)
            self.assertEqual(int(dt.sum()),3600)
            self.assertTrue(bounds[0]<=min(dt)<=max(dt)<=bounds[1])
            if bounds[0]!=bounds[1]:
                self.assertFalse(np.array_equal(dt,o.timeline(17,clock)))

    def test_mark(self):
        ms=np.array([[0,15,40,60,80,110,130],[0,15,40,60,80,110,130]])
        start=np.array([[0,2],[2,0]])
        value=np.array([[29,55],[51,18]])/200.
        sample=o.b.data(np.diff(ms,axis=1,prepend=-20),start,value,
                     np.zeros_like(ms),np.zeros_like(ms),np.zeros_like(ms))
        pred=sample.y.clone()
        pred[0,:,1]=torch.tensor([1.,1.,-1.,1.,1.,1.,1.])
        pred[0,:,2]=torch.tensor([-1.,-1.,1.,1.,-1.,1.,1.])
        pred[1,:,1]=1.
        rows,grades=o.analyse(pred,sample)
        self.assertEqual(rows[0]["offset"],[11,-15])
        self.assertEqual(rows[0]["nearest"],[11,15])
        self.assertEqual(rows[1]["offset"],[None,22])
        self.assertEqual(grades["closest"],1)
        self.assertEqual(grades["both"],1)
        self.assertEqual(grades["a_miss"],1)
        self.assertEqual(grades["ordered"],1)
        self.assertFalse(grades["passed"])


if __name__=="__main__":
    unittest.main()
