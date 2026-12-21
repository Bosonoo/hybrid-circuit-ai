"""CAVEATR. Holdouts, order, update parity and structural controls."""
import sys
from pathlib import Path
import unittest
from collections import Counter

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from caveatr_fit import (base,LOCK,build,STAGES,init,order,VERSIONS)
from caveatr_cases import frames,old,terms


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,digest=build()
        assert digest==LOCK

    def test_overlap(self):
        main,held,earlier,_=old()
        self.assertEqual(tuple(self.m),STAGES)
        self.assertEqual(self.m["novel"],held)
        self.assertEqual(self.m["earlier"],earlier)
        self.assertFalse(frames(self.m["fresh"])&(frames(main)|frames(held)|frames(self.m["lesson"])))
        self.assertEqual([len(x) for x in self.m.values()],[2048,1024,36,1024,3])

    def test_balance(self):
        counts=Counter((x["group"],x["j"]) for x in self.m["lesson"])
        self.assertEqual((len(counts),set(counts.values())),(256,{8}))
        args=Counter((x["group"],x["k"]) for x in self.m["lesson"])
        self.assertEqual((len(args),set(args.values())),(256,{8}))
        for k in ("lesson","novel","fresh"):
            for x in self.m[k]:
                if x["group"]=="order":
                    a,b=map(terms,x["text"])
                    self.assertNotEqual(a,b)
                    self.assertEqual(sorted(a),sorted(b))

    def test_init(self):
        for seed in (1,2,3):
            self.assertTrue(torch.equal(order(seed),base.order(seed)))
            for kind in VERSIONS:
                a,_=init(kind,seed)
                b,_=base.init(kind,seed)
                self.assertTrue(all(torch.equal(x,y) for x,y in zip(
                                    a.parameters(),b.parameters(),strict=True)))


if __name__=="__main__":
    unittest.main()
