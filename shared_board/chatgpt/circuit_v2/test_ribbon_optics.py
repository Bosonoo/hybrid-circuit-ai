import unittest
import torch
from ribbon_probe import measurements,score
from ribbon_optics import vertical


class Pigment(unittest.TestCase):
    def test_indistinguishable(self):
        light=torch.ones(1,3,128,128)*.5
        self.assertFalse(vertical(light,light[:,0]).any())
        light[:,:,5:12,15:22]+=1./255.
        a=vertical(light,torch.ones_like(light[:,0]))
        self.assertEqual(int((a>.99).sum()),49)

    def test_absence_and_doubles(self):
        img=torch.full((3,3,128,128),221./255.)
        want=torch.full((3,3),224./255.)
        for i in (0,1):
            img[i:,:,5:12,30+16*i:37+16*i]=0.
        img[1:,:,5:12,30:37]=224./255.
        img[2:,:,5:12,46:53]=224./255.
        values=dict(measurements(img,want))
        for i,slots in enumerate([[],[(33,8)],[(33,8),(49,8)]]):
            self.assertTrue(score(values["vertical"][i],slots)["exact"])
        self.assertFalse(score(values["plain"][0],[])["safe"])
        self.assertFalse(score([(30,8,12.)],[(30,8),(46,8)])["safe"])
