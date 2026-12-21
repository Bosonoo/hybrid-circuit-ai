"""No actual writing or task scores here. Known utilities and denied information."""
from itertools import product
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tollgate as m
import numpy as np

KEYS=list(product(range(2),range(12),range(2),range(2),range(2),range(3)))


class TestTollgate(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(1047).normal(size=(576,7))
        self.y=np.array([1-2*k[0] for k in KEYS])

    def test_no_related_training(self):
        for t,b in product(range(2),range(4)):
            train,exam=m.fold(KEYS,t,b)
            x=np.copy(self.x)
            y=np.copy(self.y)
            x[exam]*=200.
            y[exam]*=-1
            ix=t*4+b
            p=m.learn(x,y,KEYS,2)[ix]
            r=m.learn(self.x,self.y,KEYS,2)[ix]
            self.assertEqual(p[3],r[3])
            for key in p[2]:
                np.testing.assert_array_equal(p[2][key],r[2][key])
            shuffled=m.shuffled(KEYS,train,217+ix)
            self.assertTrue(all(KEYS[train[j]][4:]==KEYS[train[l]][4:] for j,l in enumerate(shuffled)))

    def test_stable_fee(self):
        w=m.learn(self.x,np.zeros(576),KEYS,1)
        votes=m.decide(self.x,w)
        self.assertTrue(all(np.allclose(v,-m.FEE) for v in votes.values()))
        self.assertEqual(m.features(self.x,"product").shape,(576,17))

    def test_value_and_random(self):
        outcomes=[dict(own=1-k[0],direct=k[0],ack=1,different=1,exchange=1,old_view=0,old_bare=0,valid=1)
                  for k in KEYS]
        x=np.ones((576,7))
        x[:,2]=self.y
        votes=m.decide(x,m.learn(x,self.y,KEYS,2))
        self.assertTrue(np.all(votes["flat"]<0.))
        best=(votes["both"]>0.).astype(int)
        self.assertEqual(best.tolist(),[1-k[0] for k in KEYS])
        stats,_=m.measure(KEYS,outcomes,best)
        self.assertEqual((stats["visits"],stats["starts"],stats["strict"]),(96,24,96))
        self.assertEqual((stats["hit"],stats["look"],stats["random_expected"]),(576,288,288.))
        decline,_=m.measure(KEYS,outcomes,1-best)
        self.assertEqual((decline["spoil"],decline["repair"],decline["hit"]),(288,0,0))

    def test_verdict(self):
        t={k:dict(n=576,tenths=200,visits=2,stale=5,over_random=5.) for k in m.ALL}
        flags={k:[0]*576 for k in m.ALL}
        flags["both"][:12]=[1]*12
        t["both"]["tenths"]=316
        self.assertTrue(m.grade(t,"both",flags)["passed"])
        for k,v in (("tenths",315),("stale",6),("visits",1),("over_random",1.99)):
            old=t["both"][k]
            t["both"][k]=v
            self.assertFalse(m.grade(t,"both",flags)["passed"])
            t["both"][k]=old


if __name__=="__main__":
    unittest.main()
