"""Toy and negative controls for TILTCUT, separate from the main grids."""
import sys
from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import prod
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from tiltcut import cost_parts, graph, interval, shell
from tiltcut_entropy import (ceil_root, constants, deficit, dot, likelihood, peak,
                              transfer, vertices)


class TestTails(unittest.TestCase):

    def test_closed_right_limit(self):
        # One cube vertex strictly beats score 1. Closed >=1 has 3 points.
        self.assertEqual(interval(((0,1),(1,2),(2,1)),1),(4,4))
        # At the midpoint 3/2, double scores. Optimizer exp(b)=sqrt(3).
        a,b=interval(((0,1),(2,2),(4,1)),3)
        self.assertLessEqual(a*a,F(256,27))
        self.assertGreaterEqual(b*b,F(256,27))
        self.assertLess(b-a,F(1,10**8))

    def test_tilt(self):
        spec=((0,1),(1,6),(2,15),(3,20),(4,15),(5,6),(6,1))
        a,b=interval(spec,4)
        val=F(3**6,2**4*7)
        self.assertLessEqual(a,val)
        self.assertGreaterEqual(b,val)
        self.assertEqual(sum(cost_parts(spec,4,6,3)),7*val)

    def test_negative_support(self):
        # First-bit score, one point at one and all 128 possible tails at zero.
        # Threshold 1/129. It lies at the population mean.
        self.assertEqual(interval(((0,128),(129,1)),1),(129,129))
        self.assertGreater(129,4*8)

    def test_shell(self):
        for n,k in [(7,3),(6,1),(6,3),(8,5)]:
            direct=Counter(-len(set(t)-set(range(k)))
                           for t in combinations(range(n),k))
            self.assertEqual(tuple(sorted(direct.items())),shell("slice",n,k))

    def test_cube_interchange(self):
        # The full path's marginal distribution after j flips conditional on
        # the endpoints differing at every site. Each edge sees the same flow.
        n=4
        for j in range(n):
            cnt=Counter()
            for v in product((0,1),repeat=n):
                for order in permutations(range(n)):
                    w=tuple(x^int(i in order[:j]) for i,x in enumerate(v))
                    cnt[w,order[j]]+=1
            self.assertEqual(len(cnt),n*2**n)
            self.assertEqual(set(cnt.values()),{6})

    def test_slice_interchange(self):
        n,k=6,3
        for j in range(k):
            cnt=Counter()
            for sel in combinations(range(n),k):
                for out in permutations(sel):
                    for into in permutations(set(range(n))-set(sel)):
                        state=frozenset(out[j:]+into[:j])
                        self.assertIn(out[j],state)
                        self.assertNotIn(into[j],state)
                        cnt[state,out[j],into[j]]+=1
            self.assertEqual(len(cnt),20*9)
            self.assertEqual(set(cnt.values()),{4})

    def test_weighted_trees(self):
        # Check gap consequence on every cut defined by a collection of trees.
        base=[frozenset(t) for t in graph()]
        self.assertEqual(len(base),16)
        mu=[prod((2,7,1,3,2,5)[j] for j in b) for b in base]
        Z=sum(mu)
        P=[[F(0)]*len(base) for _ in base]
        for i,s in enumerate(base):
            for drop in s:
                eligible=[j for j,t in enumerate(base) if s-{drop}<=t]
                total=sum(mu[j] for j in eligible)
                for j in eligible:
                    P[i][j]+=F(mu[j],3*total)
            self.assertEqual(sum(P[i]),1)
        for j in range(16):
            self.assertLessEqual(sum(P[i][j] for i in range(16) if i!=j),3)
            for i in range(16):
                self.assertEqual(P[i][j]*mu[i],P[j][i]*mu[j])
        # Compute flows in common integer units by adding one vertex at a time.
        from math import lcm
        m=lcm(*(v.denominator for row in P for v in row))
        W=[[int(m*v*mu[i]) for v in row] for i,row in enumerate(P)]
        a=[0]*65536
        f=[0]*65536
        for mask in range(1,65536):
            j=mask.bit_length()-1
            small=mask^(1<<j)
            a[mask]=a[small]+mu[j]
            shared=sum(W[j][i] for i in range(j) if small>>i&1)
            f[mask]=f[small]+m*mu[j]-W[j][j]-2*shared
            self.assertGreaterEqual(3*Z*f[mask],m*a[mask]*(Z-a[mask]))
        self.assertEqual(f[-1],0)


class TestSections(unittest.TestCase):

    def test_mixed(self):
        u=(0,3,5,5,8)
        w=(-2,1,3,9,0)
        q=8
        j,y,v=transfer(u,w,q)
        self.assertEqual(j,1)
        self.assertEqual(y,(0,5,5,6))
        self.assertGreaterEqual(dot(v,y)+5*w[j],dot(w,u))
        self.assertEqual(len(vertices(5,sum(u),q)),30)
        self.assertEqual(constants(5,sum(u),q),(24*5*4*4,90))

    def test_ceiling(self):
        self.assertEqual(ceil_root(F(4**5),5),4)
        self.assertEqual(ceil_root(F(4**5*9+1,9),5),5)
        self.assertEqual(ceil_root(F(13,7),3),2)
        self.assertEqual(deficit((1,1,1),3),1)
        self.assertEqual(deficit((0,0,3,3),3),2**12)
        self.assertEqual(peak(4,2),16)

    def test_boundary(self):
        self.assertEqual(likelihood((0,1,2),(0,2,1),2),0)
        self.assertEqual(likelihood((0,1,2),(0,1,2),2),16)
        self.assertEqual(vertices(2,0,3),((0,0),))
        self.assertEqual(vertices(2,6,3),((3,3),))


if __name__=="__main__":
    unittest.main()
