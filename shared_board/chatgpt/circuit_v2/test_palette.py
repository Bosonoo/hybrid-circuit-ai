"""Synthetic controls for the calibrated wells and paired colour study."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np
import gamut_world as world
import hue_world
from well import neighbours
from gamut import Gamut
from word_contact import identify


class OpticalSupport(unittest.TestCase):
    def test_partition(self):
        for seed in (1,2,3):
            practised=set(zip(*world.train(seed)))
            for origin in world.ORIGINS+(12410137,12430139):
                first,last,cues,wells=world.deck(origin,40)
                self.assertTrue(practised.isdisjoint(zip(first,last)))
                self.assertEqual(cues[:40],cues[40:80])
                self.assertTrue(all(q in hue_world.DENY for q in cues[80:120]))
                np.testing.assert_array_equal(np.bincount(last[:80]),[8]*10)
                self.assertTrue(np.all(last[:40]!=last[40:80]))
                for i,row in enumerate(wells):
                    self.assertIn(last[i],row)
                    self.assertIn(last[i+40],row)
                    self.assertNotIn(last[i+120],row)

    def test_cursor(self):
        # A pointer covering nine pixels of a 5 by 5 square leaves a
        # one-pixel frame. It must remain available to the hand.
        a=torch.zeros(2,16,16)
        a[0,5:10,5:10]=.72
        a[0,6:9,6:9]=0.
        a[1,6:9,6:9]=1.
        x=neighbours(a,torch.tensor([[7.,7.],[7.,7.]]))
        self.assertTrue(torch.equal(x[0],a[0]))
        self.assertFalse(x[1].any())

    def test_false_white(self):
        # Seed 2, first bank, layout 22, absent white after black.
        cue=torch.tensor([[.87718641758,.86755132675,.85202640295]])
        p=torch.full((1,3,20,20),.51)
        p[:,:,:8,0:8:2]=.19
        p[:,:,:8,1:8:2]=.81
        self.assertTrue(identify(p[:,1,:8,:8].flatten(1)).item())
        raw=Gamut.compare(type("Full",(),{"collapsed":False})(),cue,p)
        self.assertGreater(raw.max(),.03)
        self.assertFalse(neighbours(raw,torch.tensor([[16.,16.]])).any())
        p[:,:,9:14,11:16]=224/255
        raw=Gamut.compare(type("Full",(),{"collapsed":False})(),cue,p)
        self.assertEqual(int((neighbours(raw,torch.tensor([[16.,16.]]))>0).sum()),25)

    def test_translation_and_failure(self):
        r=torch.zeros(2,32,32)
        r[0,11:16,6:11]=.94
        r[0,11:16,21:26]=.94
        r[0,4:7,11]=1.
        r[1]=r[0].roll((3,2),(0,1))
        y=neighbours(r,torch.tensor([[2.,2.],[5.,4.]]))
        self.assertTrue(torch.equal(y[0].roll((3,2),(0,1)),y[1]))
        # Thin controls vanish. Equally plausible large duplicates survive.
        self.assertEqual(int(y[0].gt(0).sum()),50)
        self.assertFalse(y[0,4:7,11].any())
        self.assertTrue(torch.all(y<=r))


if __name__=="__main__":
    unittest.main()
