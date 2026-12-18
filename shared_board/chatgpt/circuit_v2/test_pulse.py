from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import unittest
from beat_cell import Beat,ARMS
from beat_world import practice
from pulse_beat import Pulse


class Tests(unittest.TestCase):
    def test_unaltered_unit_frames(self):
        x=practice(1,1,False).x[:4,:20]
        for arm in ARMS:
            a,b=Beat(arm,3),Pulse(arm,3)
            self.assertTrue(torch.equal(a(x)[0],b(x)[0]))
            self.assertTrue(torch.equal(a(x)[1],b(x)[1]))

    def test_mixed(self):
        x=practice(1,1,True).x[:4,:20]
        for arm in ARMS:
            a,b=Beat(arm,2),Pulse(arm,2)
            self.assertTrue(torch.equal(a(x,clamp=True)[0],b(x,clamp=True)[0]))
            self.assertEqual(torch.equal(a(x)[1],b(x)[1]),arm=="gru")
            blank=x.clone()
            blank[:,:,1:7]=0.
            self.assertTrue(torch.equal(a(blank)[0],b(blank)[0]))

    def test_direction_and_cuts(self):
        x=practice(2,91,True).x[:4,:50]
        for arm in ARMS:
            a=Pulse(arm,1)
            y,h=a(x)
            left,z=a(x[:,:20])
            right,v=a(x[:,20:],z)
            self.assertTrue(torch.equal(h,v))
            self.assertTrue(torch.equal(y,torch.cat((left,right),1)))
            y.sum().backward()
            self.assertTrue(all(torch.isfinite(t.grad).all() for t in a.parameters()))


if __name__=="__main__":
    unittest.main()
