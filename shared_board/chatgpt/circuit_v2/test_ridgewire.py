"""Independent edge cases for the RIDGEWIRE tables."""
import sys
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import ridgewire as rw
import ridgewire_check as rc
import markwire_cases as cases


class Boundary(unittest.TestCase):
    def test_inject(self):
        self.assertEqual(rw.inject([(1,2),(2,3),(1,)]),(2,3,1))
        with self.assertRaises(ValueError):rw.inject([(1,),(1,)])

    def test_amplitude(self):
        self.assertEqual(rw.public_gaps(2,2,0,8,None),(2,3,3))
        self.assertNotEqual(rw.public_gaps(2,2,0,8,0),rw.public_gaps(2,2,0,1,1))
        self.assertEqual(85,len(rc.erasures()))

    def test_ambiguous(self):
        edges=[(1,2),(3,4)]
        fragments=[]
        plan=rw.build(6,2)
        for last in ((3,4),(0,1)):
            w=cases.build(6,0,[(1,5),(2,3),(1,2)]+edges+[last,(3,5)])[0]
            fragments.append([rw.code(a%64,6)for a in w])
            self.assertEqual(sum(plan.words(6,fragments[-1][i])[1]for i in last),8)
            for idle in (0,1):
                correct=cases.forward(w,7)[-1]
                y=list(rw.simulate(w,6,2,idle,lambda j,i:(-1)**(j+i)))[-1]
                self.assertEqual(tuple(int(a>0)for a in y),correct)
        self.assertEqual(*fragments)

    def test_reserved(self):
        for k,m in ((3,1),(4,1),(6,2),(7,2),(10,3),(17,6)):
            p=rw.build(k,m)
            for j in range(1,k+2):
                stride=max(1,(1<<(j-1))//2000)
                for v in [*(range(0,1<<(j-1),stride)),1<<(j-1)]:
                    self.assertEqual(p.decode(j,p.words(j,v)),v)
            if p.p!=7:self.assertEqual(p.book[-1],(0,)*m)
        self.assertEqual(7,rw.build(17,6).p)
        with self.assertRaises(ValueError):rw.build(5,2)

    def test_gap7(self):
        q=rw.Channel(7,0,0,0,3,4)
        x=F(1,2)
        self.assertGreater(q.adjusted(5,x)-q.adjusted(2,x),1+x/8)
        for d in (3,4):
            with self.assertRaises(AssertionError):q.adjusted(d,x)

    def test_large(self):
        k,m=90,32
        # r=30. The last coordinate, not the 31st, carries the S bit.
        plan=rw.build(k,m)
        self.assertEqual(plan.words(91,1<<90),(0,)*31+(1,))
        w=cases.build(3,0,[(1,2)]*90+[(2,0)])[0]
        y=list(rw.simulate(w,k,m,1,lambda j,i:1,10**25))
        self.assertEqual(tuple(a>0 for a in y[-1]),(False,False,True,False))

    def test_pair_center(self):
        for i,x,r,u,v,sign in product([0,1],[F(1,2),F(1,353)],[0,1,5],
                                   range(7),range(7),[-1,1]):
            q=rw.Channel(7,0,6,r)
            b=x*(u+v)/6+i*(1-(2+F(r,6))*x+x*(u+v)/6)
            self.assertEqual(q.center(b+sign*(i+1)*x/14,x,i),(u+v)*x)

    def test_extreme(self):
        for p in (7,8,11,20,257):
            values=rc.spacings(p,10**38)
            self.assertEqual(values["spacings"],9*(p-2))
            self.assertEqual(values["tents"],18*(p-1))

    def test_all_masks(self):
        w=cases.build(6,2,[(0,2),(1,2),(1,3),(0,4),(2,5)])[0]
        for i,mask in product((0,1),range(32)):
            results=list(rw.simulate(w,4,1,i,rc.faults(3+mask)))
            for out,labels in zip(results,cases.forward(w,5)[1:],strict=True):
                self.assertEqual(tuple(int(v>0)for v in out),labels)


if __name__=="__main__":
    unittest.main()
