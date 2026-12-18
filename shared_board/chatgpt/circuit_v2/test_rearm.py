import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from rearm import depress


class Exposure(unittest.TestCase):
    def test_only_reliable_novel_evidence(self):
        original=torch.eye(4)[:1].repeat(6,1)
        pattern=torch.tensor([[1.,0,0,0],[0.,1,0,0],[0.,0,0,0],[0.,.6,0,0],
                              [0.,0,1,0],[1.,1,0,0]])
        active=torch.ones(6,1)
        active[4]=0.
        now,z=depress(original,pattern,active,torch.full((6,1),.5))
        torch.testing.assert_close(z[:5,0],torch.tensor([.5,0.,.5,.5,.5]))
        for j in (0,2,3,4):
            self.assertTrue(torch.equal(now[j],original[j]))
        self.assertTrue(torch.equal(now[1],pattern[1]))
        self.assertAlmostEqual(float(z[5]),.5/(2.**.5),places=5)
        _,again=depress(now,pattern,active,torch.full((6,1),.5))
        torch.testing.assert_close(again,torch.full_like(again,.5))

    def test_no_new_trigger_without_memory(self):
        empty=torch.zeros(1,4)
        v=torch.tensor([[1.,0.,0.,0.]])
        stored,gain=depress(empty,v,torch.ones((1,1)),torch.ones(1,1)*.6)
        self.assertTrue(torch.equal(v,stored))
        self.assertAlmostEqual(float(gain),.6)


if __name__=="__main__":
    unittest.main()
