"""Unit checks for an extra input current. Synthetic classroom only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
from relay import couple
from relay_test import contacts,erase,histories,HISTORIES,LESSON,lessons,concatenate
from paper_window import Pad
from collections import namedtuple


class Tests(unittest.TestCase):
    def test_evidence(self):
        bits=torch.cartesian_prod(*(torch.arange(2) for _ in range(3))).bool()
        a,b,c=bits.split(1,1)
        item=torch.randn(8,128)
        value=torch.randn_like(item)
        z=couple(item,value,a,b,c)
        self.assertTrue(torch.equal(z[6],value[6]))
        self.assertTrue(torch.equal(z[bits.sum(1)!=2],item[bits.sum(1)!=2]))
        self.assertTrue(torch.equal(z[[3,5]],item[[3,5]]))

    def test_classroom(self):
        pad=Pad("cpu")
        batch=[lessons.content(pad,LESSON+62,2,arm,HISTORIES)
               for arm in ("learn","sham","shuffled","stale")]
        all_teaching=concatenate(batch)
        self.assertTrue(torch.equal(all_teaching.copies[:4].repeat(4,1),all_teaching.copies))
        self.assertTrue(all_teaching.delay[-4:].all())
        self.assertFalse(all_teaching.mark[4:8].any())
        self.assertEqual(int(all_teaching.rewire.sum()),4)
        a,b=lessons.sheets(all_teaching)
        self.assertTrue(torch.equal(torch.cat((a.copies,b.copies[:,:31]),1),all_teaching.copies))

    def test_contact_shapes(self):
        Z=namedtuple("Z","recent extra_ink")
        z=Z(torch.arange(6*512).view(6,16,32),torch.ones(6,31,8))
        signal=contacts(z)
        self.assertEqual(signal.shape,(6,95*8))
        self.assertTrue(torch.equal(signal[:,:512],z.recent.flatten(1)))
        self.assertEqual(int(signal[:,512:].sum()),6*31*8)

    def test_carry(self):
        Z=namedtuple("Z","recent extra_ink held")
        Before=namedtuple("Before","live body")
        vec=torch.arange(4)[:,None].float()
        prior=Before(Z(vec,vec,vec),vec)
        wiped=histories("cpu",erase(prior),0)
        self.assertTrue(torch.equal(wiped.body,vec.repeat(25,1)))
        self.assertTrue(torch.equal(wiped.live.held,wiped.body))
        self.assertFalse(wiped.live.recent.any())
        self.assertTrue(torch.equal(prior.live.extra_ink,vec))


if __name__=="__main__":
    unittest.main()
