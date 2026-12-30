"""Independent checks on signs and the flag distribution."""
from fractions import Fraction as F
from itertools import combinations,product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltwire as t
import tiltwire_poly as p


class Tests(unittest.TestCase):
    def test_exact_signs(self):
        for a,k in [(1,"plus"),(-1,"minus")]:
            y=t.u.prod([(a,),t.R,t.R,t.P,t.P,t.P])
            z,c=p.analyze(y)
            self.assertEqual((k,3,2,a,a,0),z)
            self.assertEqual(c,[])
        self.assertEqual(p.analyze((0,0,0))[0][0],"zero")

    def test_nonbinary_roots(self):
        seq=[F(1,103),F(1,3),F(2,3),F(66,67)]
        d=p.prod([(-u,1)for u in seq]+[(1,0,1),(-seq[0],1),(-seq[2],1)])
        a,c=p.analyze(d)
        self.assertEqual(a[-1],4)
        for u,(l,h,b,e)in zip(seq,c,strict=True):
            self.assertLess(l,u)
            self.assertLess(u,h)
            self.assertLessEqual(h-l,F(1,2**45))
            self.assertEqual(b==e,u in (seq[0],seq[2]))

    def test_midpoint(self):
        seq=[F(1,4),F(1,2),F(3,4)]
        poly=p.prod([(-u,1)for u in seq*2])
        a,c=p.analyze(poly)
        self.assertEqual(a[-1],3)
        self.assertEqual([q[:2]for q in c],[(x,x)for x in seq])

    def test_near_boundary(self):
        x=F(1,2**68)
        y=1-2*x
        z=p.prod([(-x,1),(-y,1),(-2*x,1),(-y,1),t.P,t.R])
        a,c=p.analyze(z)
        self.assertEqual(a[1:3],(1,1))
        self.assertEqual(a[5],3)
        for root,(lo,hi,_,_)in zip((x,2*x,y),c,strict=True):
            self.assertLessEqual(lo,root)
            self.assertLessEqual(root,hi)

    def test_high_variation_no_root(self):
        z=p.prod([p.clean((F(1,4)+F(1,999999),-1,1))]*4)
        self.assertEqual(p.analyze(z)[0],("plus",0,0,1,1,0))

    def test_labeled(self):
        # Count each orbit by direct roster enumeration with a fixed opening.
        n=7
        weights=[(i%3)-1 for i in range(36)]
        deck=t.w.t.make()
        keys={(r["a"]==0,r["c"]==0,len({r["a"],r["b"]}&{r["c"],r["d"]}),r["real"],r["second"]):r["j"]for r in deck}
        groups={}
        for a,b in product(combinations(range(n),2),repeat=2):
            for x,y in product((0,1),repeat=2):
                j=keys[0 in a,0 in b,len(set(a)&set(b)),x,y]
                move=bool(x and 0 in a or y and 0 in b)
                self.assertEqual(move,deck[j]["moved"])
                groups[j]=groups.get(j,0)+1
        self.assertEqual(len(groups),36)
        for v in (F(1,6),F(3,4),F(1)):
            for label in t.RULES:
                a,b=0,0
                for j,r in enumerate(deck):
                    if label=="moved"and not r["moved"]:continue
                    h=j%4
                    z=(v if h>=2 else 1-v)*(v if h%2 else 1-v)
                    if label!="types":z*=groups[j]
                    a+=z*weights[j]
                    b+=z
                k,d=t.factors(deck,n,weights,label)
                self.assertEqual(p.value(k,v)/(d-v if d else 1),a/b)

    def test_previous(self):
        data,coeff,c=t.results(True)
        self.assertEqual(len(data),12)
        r=next(t0 for t0 in data if t0["size"]=="first"and t0["arm"]=="tied"and t0["law"]=="moved")
        self.assertEqual((r["both"],r["shape"],r["half"]),(1,"minus","-41281/1336608"))
        self.assertTrue(coeff)
        self.assertFalse(c)


if __name__=="__main__":unittest.main()
