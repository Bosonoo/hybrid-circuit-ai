"""Invariance, counter-examples and isolation of optical reliability checks."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from linecheck import alignment,energy,voltage
from fit_linecheck import practice,fit


class Checks(unittest.TestCase):
    def setUp(self):
        self.known=torch.rand(2,95,8,generator=torch.Generator().manual_seed(47501))

    def test_constant_ink_cannot_match(self):
        other=self.known[:1]*0.
        self.assertEqual(float(alignment(self.known,other)),0.)
        self.assertTrue(torch.isfinite(alignment(self.known,other+.5)).all())

    def test_invariance(self):
        shifted=self.known*.75+torch.arange(8)[None,None,:]*.02
        score=alignment(self.known,shifted)
        torch.testing.assert_close(score,torch.ones_like(score))
        self.assertFalse(torch.allclose(energy(shifted),energy(self.known)))

    def test_scramble(self):
        shuffled=self.known.roll(7,1)
        self.assertLess(float(alignment(self.known,shuffled).max()),.2)
        torch.testing.assert_close(energy(self.known),energy(shuffled))

    def test_mix_does_not_cross_visitors(self):
        noisy=self.known.flip(1)
        expected=alignment(self.known,self.known[:1])
        test=alignment(self.known,torch.cat((noisy,self.known[:1])))
        torch.testing.assert_close(expected,test[2:])

    def test_blind_spot(self):
        # This deliberately small change can pass a global check.
        local=self.known.clone()
        local[:,[1,4]]=local[:,[4,1]]
        self.assertGreater(float(alignment(self.known,local).min()),.90)

    def test_label_recovery_and_replay(self):
        a,b=practice(3,self.known,128)
        pair=practice(3,self.known,128)
        self.assertTrue(torch.equal(a,pair[0]) and torch.equal(b,pair[1]))
        levels=alignment(self.known,a)
        weights=fit(levels,b)
        self.assertTrue(torch.equal(weights,fit(levels,b)))
        self.assertTrue(torch.equal((voltage(levels,weights)[:,0]>.5),b))


if __name__=="__main__":
    unittest.main()
