from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import interval


class ClockProof(unittest.TestCase):
    def test_intervals_have_every_deadline(self):
        for k in interval.SCHEDULES:
            ms=interval.schedule(k)
            self.assertEqual(ms.sum(),3000)
            self.assertTrue((ms>0).all())
            t=ms.cumsum()
            result=interval.judge(t,t)
            self.assertEqual((result["familiar"],result["long"],result["exact"],result["within"]),(20,10,9,9))
            self.assertEqual(result["never"],0)
            self.assertEqual(interval.judge(np.zeros_like(t),t)["never"],9)

    def test_first_error_stays_counted(self):
        t=interval.schedule("20ms").cumsum()
        predicted=t.copy()
        predicted[0]=2000
        result=interval.judge(predicted,t)
        self.assertEqual(result["within"],0)
        self.assertEqual(result["crossings"],[20]*9)
        self.assertEqual(result["familiar"],20)

    def test_early_threshold_does_not_need_future_frames(self):
        t=interval.schedule("25ms").cumsum()
        predicted=t-.01
        result=interval.judge(predicted,t)
        self.assertEqual(result["within"],0)
        self.assertEqual(result["crossings"][0],225)

    def test_fitting_excludes_later_and_intermediate_frames(self):
        t=interval.schedule("20ms").cumsum()
        v=torch.tensor(t,dtype=torch.double)[:,None]
        w=interval.learn(v,t)
        v[(t>2000)|(t%100!=0)]=10000.
        u=interval.learn(v,t)
        self.assertTrue(torch.equal(u[0],w[0]))
        self.assertEqual(u[1:],w[1:])


if __name__=="__main__":
    unittest.main()
