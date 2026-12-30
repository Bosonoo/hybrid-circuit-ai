"""Exhaustions at small sizes and finite controls for SLICECAP."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from slicecap import aligned, coeffs, counts, cycle


class TestCap(unittest.TestCase):

    def test_hinge(self):
        for L,r,k,m in [(16,4,1,7),(6,3,1,3),(9,5,3,6),(7,3,2,5)]:
            top=total=0
            for A in combinations(range(L),r):
                i=sum(j<m for j in A)
                total+=max(k+1-i,0)
                top+=int(i==k)
            self.assertEqual(coeffs(L,r,k,m),(total,top))
            self.assertEqual(top*comb(L,m),comb(r,k)*comb(L-r,m-k)*comb(L,r))

    def test_fractional(self):
        # All 3^6 half-integral vectors, with equal sum 3, against 20 triples.
        L=6
        r,k,m=3,1,3
        score,_=coeffs(L,r,k,m)
        checked=0
        for u in product(range(3),repeat=L):
            if sum(u)!=2*m:
                continue
            h=sum(max(0,2*(k+1)-sum(u[i] for i in A)) for A in combinations(range(L),r))
            self.assertLessEqual(h,2*score)
            checked+=1
        self.assertEqual(checked,141)

    def test_rotations(self):
        for L,r,a,b in [(16,4,F(1,4),F(1,2)),(11,5,F(1,5),F(2,3)),
                        (12,3,F(1,3),F(4,9)),(8,3,F(1,3),F(3,5))]:
            k,j,q=counts(L,r,a,b)
            Y=cycle(L,r,a,b)
            self.assertEqual(len(Y),q)
            for y in Y:
                self.assertEqual((sum(y[:r]),sum(y[r:])),(k,j))
            self.assertEqual(tuple(F(sum(col),q) for col in zip(*Y)),(a,)*r+(b,)*(L-r))

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            aligned(8,2,F(1,4),F(1,2))


if __name__=="__main__":
    unittest.main()
