"""Bounded response tests with arbitrary translations and matched negatives."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from paperlight import isolated


class LocalResponse(unittest.TestCase):
    def test_shifted_and_uniform(self):
        x=torch.zeros(4,128,128)
        for i,(u,v) in enumerate(((11,18),(39,70),(88,12),(117,110))):
            x[i,v-3:v+4,u-3:u+4]=1.
        torch.testing.assert_close(isolated(x),x)
        self.assertEqual(float(isolated(torch.ones_like(x)).sum()),0.)
        self.assertEqual(float(isolated(torch.zeros_like(x)).sum()),0.)
        torch.testing.assert_close(isolated(.4+.6*x),.6*x)

    def test_no_choice_between_matches(self):
        x=torch.zeros(1,128,128)
        x[0,31:38,61:68]=.8
        x[0,31:38,84:91]=.8
        y=x.clone()
        y[0,:14]=1.
        y[0,107:]=1.
        torch.testing.assert_close(isolated(y),x)

    def test_scale_limit_and_gradients(self):
        x=torch.zeros(1,128,128)
        x[0,46:80,33:110]=1.
        x.requires_grad_()
        result=isolated(x)
        self.assertEqual(float(result.detach().max()),0.)
        result.sum().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))


if __name__=="__main__":
    unittest.main()
