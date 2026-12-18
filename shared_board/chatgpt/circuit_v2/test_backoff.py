"""Physical failures, stale frames, confirmed progress and held random streams."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from backoff import charge,polarization
from fit_backoff import trials,DEPTH


def light(s=0.,p=0.,debt=0.,turn=False):
    mirror=torch.tensor([[1.,p,debt,0.]]) if turn else torch.zeros(1,4)
    copy=torch.tensor([[p,0.,debt,0.]]) if not turn else torch.zeros(1,4)
    return SimpleNamespace(recent=torch.zeros(1,512),extra_ink=torch.zeros(1,31,8),
               mismatch=torch.tensor([[s]]),mirror=mirror,scribe=copy)


class Retry(unittest.TestCase):
    def test_same_event_in_both_directions(self):
        for page in (False,True):
            flag=torch.tensor([[page]])
            first=light(turn=page)
            failed=light(0.,0.,1.,page)
            p,d=charge(first,failed,flag,~flag)
            self.assertEqual(float(p),.5)
            self.assertTrue(d)
            failed.mismatch=p
            q,d=charge(failed,failed,flag,~flag)
            self.assertEqual(float(q),.5)
            first.mismatch=q
            v,_=charge(first,failed,flag,~flag)
            self.assertEqual(float(v),.75)
            good=light(.5,1.,0.,page)
            self.assertEqual(float(charge(first,good,flag,~flag)[0]),0.)

    def test_no_progress_on_hidden_or_frozen_receipt(self):
        frozen=torch.tensor([[False]])
        before=light(.875,0.,0.)
        after=light(.875,1.,1.)
        self.assertEqual(float(charge(before,after,frozen,frozen)[0]),.875)
        self.assertFalse(charge(before,after,frozen,frozen)[1])

    def test_new_effect_can_clear_charge_without_seeing_a_label(self):
        for name in ("recent","extra_ink"):
            off=torch.tensor([[False]])
            before=light(.75)
            after=light(.75)
            getattr(after,name).fill_(.5)
            self.assertEqual(float(charge(before,after,off,off)[0]),0.)

    def test_only_observed_trials_count_towards_the_loss(self):
        x,use,y=trials(torch.Generator().manual_seed(922),64,(0.,0.))
        self.assertTrue(y.all() and use[:,0].all() and not use[:,1:].any())
        x,use,y=trials(torch.Generator().manual_seed(922),64,(1.,0.))
        self.assertTrue(use.all() and not y.any())
        self.assertTrue(torch.equal(x[0],1.-.5**torch.arange(DEPTH)))
        self.assertEqual(float(x.max()),.96875)

    def test_first_prediction_precedes_unknown_effect(self):
        a=trials(torch.Generator().manual_seed(741),512,(.02,.06))
        b=trials(torch.Generator().manual_seed(987),512,(.24,.38))
        same=torch.ones(512,dtype=torch.bool)
        for i in range(DEPTH):
            for j in (0,1):
                self.assertTrue(torch.equal(a[j][same,i],b[j][same,i]))
            same&=(a[2][:,i]==b[2][:,i])


if __name__=="__main__":
    unittest.main()
