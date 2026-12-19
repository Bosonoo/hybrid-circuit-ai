"""Small numerical tests for the decision at a real end-of-message pulse."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import sift as s


class DecisionTest(unittest.TestCase):
    def test_shift(self):
        g=torch.Generator().manual_seed(257)
        x=torch.zeros(3,s.BASE)
        a=x[:,:s.FEATURES].view(3,s.CELLS,s.WIRES)
        fragment=torch.randn(4,s.WIRES,generator=g)
        a[0,:4]=fragment
        a[1,10:14]=fragment
        a[2,5:9]=fragment.flip(0)
        values=s.features(x)
        self.assertTrue(torch.allclose(values[0],values[1]))
        self.assertFalse(torch.allclose(values[0],values[2]))

    def test_silence_and_margin(self):
        x=torch.zeros(2,s.BASE)
        x[0,:12]=1.
        x[1,-s.WIRES:]=1.
        decision=s.Decision()
        base=torch.nn.functional.linear(x,decision.weight,decision.bias)
        out=decision(x)
        self.assertEqual(float(out[0].detach()),-s.MARGIN)
        self.assertTrue(torch.equal(base[1],out[1]))


if __name__=="__main__":
    unittest.main()
