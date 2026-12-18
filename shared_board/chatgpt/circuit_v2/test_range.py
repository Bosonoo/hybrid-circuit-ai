"""The change to speed practice is independent of any desktop fixture."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest

import torch
from fit_steady import estimate,series
from fit_range import lessons,measure,LIMIT
from steady import gain,regulate


class Boundary(unittest.TestCase):
    def test_old_distribution_misses_middle(self):
        for seed in (1,2,3):
            v,y=series(seed,False)
            peak=v.max(1).values
            self.assertFalse(((peak>.24)&(peak<.36)).any())
            old=measure(seed,estimate(v,y))
            self.assertGreater(old["early"],0)
            inputs,stops=lessons(seed)
            self.assertEqual((inputs.amax(1)<=LIMIT).double().tolist(),stops.tolist())
            self.assertEqual(int(stops.sum()),1024)
            coeff=estimate(inputs,stops)
            new=measure(seed,coeff)
            self.assertTrue(new["passed"])
            self.assertLess(new["crossing"],LIMIT)
            self.assertGreater(new["crossing"],.29)
            self.assertEqual(new["early"],0)
            self.assertGreater(new["withheld"],0)

    def test_continuous_threshold_and_held_contacts(self):
        c=estimate(*lessons(2))
        v=torch.tensor([.0,.27,.30,.30379,.30692,1.,5.])
        duty=gain(v,torch.zeros_like(v),c)
        self.assertTrue(torch.equal(duty,gain(torch.zeros_like(v),v,c)))
        self.assertTrue((duty[:-1]>=duty[1:]).all())
        self.assertEqual((duty>=.65).tolist(),[True,True,False,False,False,False,False])
        sig=torch.ones(len(v),5)
        down=torch.ones(len(v),3)
        enabled=torch.ones(len(v),1,dtype=torch.bool)
        self.assertTrue(torch.equal(regulate(down,sig,duty[:,None],enabled),sig))
        actual=regulate(down*0.,sig,duty[:,None],enabled)
        self.assertTrue(torch.equal(actual[:,:2],duty[:,None].expand(-1,2)))
        self.assertTrue(torch.equal(actual[:,2:],sig[:,2:]))


if __name__=="__main__":
    unittest.main()
