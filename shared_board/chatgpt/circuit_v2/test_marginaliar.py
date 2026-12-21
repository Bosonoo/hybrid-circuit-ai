"""The only intervention is release of the page at a word boundary."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from marginaliar_release import Release,RELEASE
from inset_cell import Reading,Inset


class Field:
    initial=deposit=None
    currents=Inset.currents
    combine=Inset.combine

    def __init__(self):
        self.alphabet=torch.eye(6)
        self.data=Reading(self.alphabet[[1,3]][None]*9.,torch.ones(1),
                  torch.tensor([10.]),torch.tensor([-13.]),torch.ones(1))
    def attend(self,key,cue):
        return self.data


class Checks(unittest.TestCase):
    def test_no_change_to_letters_or_attention(self):
        f=Field()
        new=Release(f)
        r=new.attend(None,None)
        self.assertTrue(torch.equal(r.value,f.data.value))
        self.assertEqual(r.release.item(),RELEASE)
        self.assertLess(f.data.release.item(),0.)
        current,extra=new.currents(r)
        old,orig=f.currents(f.data)
        self.assertTrue(torch.equal(old,current))
        self.assertEqual(extra[0,1].item(),0.)
        self.assertGreater(orig[0,1].item(),.99)
        self.assertEqual(extra[0,0].item(),orig[0,0].item())
    def test_writer_can_stop_or_continue(self):
        f=Release(Field())
        t=f.currents(f.attend(None,None))
        for idx in (2,3,5):
            proposed=torch.eye(6)[[idx]]*4.
            held=f.combine(proposed,t,1)
            self.assertTrue(torch.equal(held,proposed))
            self.assertEqual(f.combine(proposed,t,0).argmax().item(),1)
    def test_no_gate(self):
        f=Release(Field())
        s=f.attend(None,None)._replace(enable=torch.tensor([0.]))
        self.assertEqual(f.currents(s)[1].abs().sum().item(),0.)

if __name__=="__main__":
    unittest.main()
