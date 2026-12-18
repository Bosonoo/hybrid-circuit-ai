from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from paperlight import Studio,isolated
from flow import Flow
from rimlight import ShadeWell,Lumen,conservative
from phase_check import limit


class Split(unittest.TestCase):
    def test_origins(self):
        self.assertIs(ShadeWell.current,Studio.current)
        self.assertIs(Flow.spectral,Studio.spectral)
        self.assertIs(Lumen.current,Flow.current)
        self.assertIs(Lumen.spectral,ShadeWell.spectral)

    def test_inhibitory_blind_spot(self):
        x=torch.zeros(1,128,128)
        x[0,44:49,8:75]=1.
        x[0,45:48,64:67]=0.
        x[0,66:73,31:38]=1.
        original=isolated(x)
        self.assertGreater(float(original[0,:50].sum()),0.)
        safe=conservative(x,torch.tensor([[65.,46.]]))
        self.assertEqual(float(safe[0,:50].sum()),0.)
        self.assertEqual(float(safe.sum()),49.)
        self.assertFalse(bool((safe>original).any()))

    def test_cursor_never_supports_a_choice(self):
        x=torch.zeros(1,128,128)
        p=torch.tensor([[25.,31.]])
        x[:,30:33,24:27]=1.
        self.assertEqual(float(conservative(x,p).sum()),0.)
        x[:,28:35,22:29]=1.
        self.assertEqual(float(conservative(x,p).sum()),40.)

    def test_weak_drive(self):
        for power in (.80,.90,.98,.995):
            row=limit(power)
            self.assertLess(row["prior"],row["scaled_time"])
            self.assertAlmostEqual(row["scaled_time"],power)
        self.assertAlmostEqual(limit(1.)["prior"],1.)


if __name__=="__main__":
    unittest.main()
