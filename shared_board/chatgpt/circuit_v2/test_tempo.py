"""Check for timing shortcuts, split overlap and unchanged inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import numpy as np
import torch
import beat_world as b
import tempo_world as u


class TimingLesson(unittest.TestCase):
    def test_contrast(self):
        for s in (1,2,3):
            a=b.practice(s,33,True)
            q=u.practice(s,33)
            self.assertTrue(np.array_equal(a.digits,q.digits))
            self.assertTrue(np.array_equal(a.ms,q.ms))
            self.assertTrue(np.array_equal(a.starts,np.sort(q.starts,axis=1)))
            self.assertEqual(int((q.starts[:,0]>0).sum()),16)
            self.assertTrue(torch.equal(a.x[:,:,[0,5,6,7]],q.x[:,:,[0,5,6,7]]))
            self.assertTrue(torch.equal(a.y[:,:,3:],q.y[:,:,3:]))
            self.assertFalse(set(map(tuple,q.digits))&set(b.pairs(True)))

    def test_lag(self):
        a=u.fresh("10uneven",False)
        b2=u.fresh("10uneven",True)
        self.assertTrue(np.array_equal(a.starts,b2.starts[:,::-1]))
        self.assertTrue(np.array_equal(a.digits,b2.digits))
        self.assertTrue(torch.equal(a.x[:,:,[0,5,6,7]],b2.x[:,:,[0,5,6,7]]))
        self.assertTrue(np.all(a.ms[:,-1]==5000))
        self.assertFalse(bool(a.x[:,:8,1:5].any()))


if __name__=="__main__":
    unittest.main()
