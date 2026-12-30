"""Small independent controls before TILTSPLIT."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tiltsplit import (base,weightspectrum,score_splits,split_stats,one_site,
                       literal,zrange,certified,pair_data,scores,cost_upper)


class TestSplit(unittest.TestCase):
    def both(self,w,t,level):
        seq=weightspectrum(base(w),t)
        a=[(x,n) for x,n,v in seq if v>level]
        k=len(w)
        one,best=literal(a,k)
        self.assertEqual((one,best),split_stats(score_splits(w,t),level,k))
        self.assertEqual(one,one_site(a,k))
        u,_,box=pair_data(w,a,t)
        self.assertEqual(box,best==0)
        return u,seq,F(best,sum(n for x,n in a)**2)

    def test_full(self):
        u,_,v=self.both(((1,3,4),(7,9)),((0,1,2),(0,1)),-1)
        self.assertEqual((u,v),((0,0),0))

    def test_single(self):
        u,_,v=self.both(((1,2,3),),((1,3,1),),1)
        self.assertEqual((v,u),(0,(2,)))

    def test_corner(self):
        u,seq,v=self.both(((1,1),)*2,((0,1),)*2,0)
        self.assertEqual(v,F(1,9))
        self.assertEqual(certified(u,scores(seq),0,False,False,v),(v,v))

    def test_interior(self):
        u,seq,v=self.both(((1,1),)*6,((0,1),)*6,4)
        # At most one zero, split the six bits into two triples.
        self.assertEqual(v,F(9,49))
        lo,hi=certified(u,scores(seq),4,False,False,v)
        self.assertTrue(0<lo<=hi<v)

    def test_unequal(self):
        for t in (0,1,2,3,4,5,6):
            self.both(((5,6),(8,2,4),(1,5,2),(1,1)),
                      ((1,0),(1,2,0),(0,3,3),(1,0)),t)

    def test_optimizer(self):
        self.assertEqual(zrange((0,0,0)),(1,1))
        a,b=zrange((F(2),F(3)))
        self.assertTrue(6*a*a<=1<=6*b*b)
        self.assertEqual(zrange((F(1),F(1),F(1))),(F(1,2),F(1,2)))

    def test_log(self):
        self.assertTrue(F(693147,10**6)<cost_upper(F(1,2),20)<F(693148,10**6))
        self.assertTrue(cost_upper(F(2,3),4)>cost_upper(F(2,3),9))


if __name__=="__main__":
    unittest.main()
