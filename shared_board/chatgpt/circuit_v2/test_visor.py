from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from contract import Observation,LINES
from mail_hand import BOTTOM
from visor import isolate


class Inhibition(unittest.TestCase):
    def test_no_evidence_no_rim_and_hand(self):
        light=torch.zeros(3,3,128,128)
        light[:,:,:1,76]=.7
        light[:,:,110:,2:10]=.1
        light[:,:,115:118,12:15]=.9
        obs=Observation(light,torch.tensor([[13.,116.]]*3),torch.zeros(3,2),torch.zeros(3,3),
                      torch.zeros(3,LINES),torch.full((3,),.02),torch.zeros(3),torch.ones(3,dtype=torch.bool))
        mask=torch.tensor([[False],[True],[True]])
        rim=torch.tensor([[1.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,1.]])
        result=isolate(obs,mask,rim)
        self.assertTrue(torch.equal(light[:2],result.pixels[:2]))
        self.assertTrue(torch.equal(light[:,:,:BOTTOM],result.pixels[:,:,:BOTTOM]))
        self.assertTrue((result.pixels[2,:,115:118,12:15]==.9).all())
        self.assertTrue((result.pixels[2,:,110:,2:10]==.7).all())
        self.assertTrue((obs.pixels[2,:,110:,2:10]==.1).all())
        for x,y in zip(obs[1:],result[1:],strict=True):
            self.assertIs(x,y)


if __name__=="__main__":
    unittest.main()
