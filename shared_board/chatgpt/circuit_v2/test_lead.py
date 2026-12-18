"""Simultaneous corrections must not interrupt an intentional drag."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from lead import intention
from steady import regulate


class Prediction(unittest.TestCase):
    def test_intention(self):
        c=torch.tensor([24.,-80.])
        drive=torch.tensor([[.7,.1,.2,.2,.9],[.1,.7,.2,.2,.1],[.7,.7,.2,.2,.9],[.1,.1,.3,.6,.8]])
        gain=intention(drive,c)
        self.assertEqual((gain>.65).flatten().tolist(),[False,True,True,False])
        buttons=torch.zeros(4,3)
        buttons[:,1]=1.
        open_path=torch.tensor([[True],[True],[True],[False]])
        signal=torch.tensor([[.8,.85,.7,.6,.5]]).repeat(4,1)
        altered=regulate(buttons,signal,gain,open_path)
        self.assertTrue((altered<=signal).all())
        self.assertTrue(torch.equal(altered[:,1:],signal[:,1:]))
        self.assertEqual((altered[:,0]>.65).tolist(),[False,True,True,True])
        self.assertFalse(regulate(buttons,signal*0.,gain,open_path).any())


if __name__=="__main__":
    unittest.main()
