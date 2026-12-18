"""The transfer is in the input geometry, never a phrase lookup at runtime."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from credible import integrate,proof
from series_order import rotate
from transfer_test import cases
from verb_transfer import expand,split
from width_world import practice


class Opening(unittest.TestCase):
    def test_one_direction_survives_an_unseen_tail(self):
        g=torch.Generator().manual_seed(661)
        x,y=torch.randn(2,40,generator=g)*.04
        d=x-y
        for t in torch.randn(7,40,generator=g).split(1):
            x=rotate(x[None],t)[0]
            y=rotate(y[None],t)[0]
            d=rotate(d[None],t*0.)[0]
        torch.testing.assert_close(x-y,d)
        old=torch.nn.functional.normalize(y[None],dim=1)
        right=expand(old,d[None])
        wrong=expand(old,d[None],True)
        self.assertEqual(right.shape,wrong.shape)
        self.assertLess(float((x-(x @ right.T) @ right).norm()),1.e-5)
        self.assertGreater(float((x-(x @ wrong.T) @ wrong).norm()),.02)

    def test_no_positive_practice_overlap(self):
        samples=cases()
        seen=set()
        for i in (1,2,3):
            for group in practice(i):
                seen.update(group)
        for tag,data in samples.items():
            messages=[s for s,_,_ in data]
            self.assertEqual(len(messages),len(set(messages)))
            self.assertFalse(seen.intersection(messages))
            self.assertLessEqual(max(map(len,messages)),47)
        self.assertEqual(sum(len(r) for r in samples.values() if r[0][1]==-1),640)
        self.assertEqual(sum(len(samples[k]) for k in ("in","with")),160)
        self.assertEqual(split("Paint a blue house."),("Paint ","a blue house."))


class Reliability(unittest.TestCase):
    def test_uses_matching_ink_only(self):
        g=torch.Generator().manual_seed(147)
        known=torch.rand(2,95,8,generator=g)
        base=known[:1]*.9+.05
        rolls=torch.cat((base,base.roll(7,1),base*0.,base*0.),0)
        signal=base[0,26].expand(4,-1).clone()
        signal[-1]=known[1,20]
        passed=proof(known,rolls,signal,torch.tensor([-15.,35.]))
        self.assertEqual(passed[:,0].tolist(),[True,False,False,True])

    def test_only_reads_charge(self):
        no=torch.tensor([[False]])
        yes=~no
        unit=torch.zeros((1,1))
        self.assertEqual(float(integrate(unit,yes,no,no)),0.)
        self.assertEqual(float(integrate(unit,yes,yes,yes)),0.)
        a=integrate(unit,yes,yes,no)
        self.assertEqual(float(a),.5)
        self.assertEqual(float(integrate(a,yes,no,no)),.5)
        b=integrate(a,yes,yes,no)
        self.assertEqual(float(b),.75)
        self.assertEqual(float(integrate(b,no,yes,no)),0.)


if __name__=="__main__":
    unittest.main()
