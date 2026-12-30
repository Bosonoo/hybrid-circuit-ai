"""Local checks, independent of the full representative study."""
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowslice as rs
import rowslice_bits as bit
from gapcurve_exact import measured
from allrival import harms


class TestSlice(unittest.TestCase):

    def test_disjoint_few_rows(self):
        w = ((1,2,2,2,1),(2,1,2,2,1),(2,2,1,2,1),
             (2,2,2,1,1),(2,2,2,2,2))
        t=F(7,11)
        marks=tuple((j,1) for j in range(4))
        bank=rs.compressed(w,2,t,marks)
        self.assertEqual(len(bank),4)
        # There is a fifth singleton, (4,2), outside the four chosen marks.
        self.assertEqual(rs.fractional(w)[0],5)
        self.assertEqual(rs.fractional(tuple(x[:-1]+(1,) for x in w))[0],4)
        rs.verify_witness(w,2,bank,t,rs.limiting(t,4))

    def test_many_to_one(self):
        w = ((1,2,3,1,1),(1,2,3,2,1),(1,2,3,3,1))
        t=F(5,8)
        tau, choice = rs.fractional(w)
        self.assertEqual(tau,1)
        rs.verify_witness(w,3,rs.witnesses(w,3,t,tau,choice),t,F(7,16))
        self.assertEqual(rs.ordered(w,t)[0],F(7,16))
        with self.assertRaises(AssertionError):
            rs.witnesses(w,3,F(1,3),tau,choice)

    def test_absent_symbol(self):
        w = ((1,2,3,1,2),)
        t=F(5,9)
        self.assertEqual(rs.ordered(w,t)[0],t)
        rs.verify_witness(w,4,rs.witnesses(w,4,t,*rs.fractional(w)),t,t)

    def test_probabilities_matter(self):
        # Equal first-rival score does not identify a zero mass on the rival.
        self.assertEqual(rs.literal_row([F(1,4)]),(F(1,2),F(3,4)))
        self.assertEqual(rs.column(F(1,2),[{2:F(1,2)}],2),(F(1,2),F(0)))
        with self.assertRaises(AssertionError):
            rs.literal_row([F(10,9)])

    def test_linear_upper(self):
        L,r,t=7,3,F(6,7)
        w=rs.layer(L,r)
        bank=rs.spikes(L,r,t)
        u=rs.incidence_cost(L,r,t)
        self.assertEqual(measured(bank,harms(w,2)),(u,u,t))
        self.assertEqual(len(bank),L)
        # A very high level permits spikes. At the kink they may overflow.
        with self.assertRaises(AssertionError):
            rs.spikes(7,3,F(1,2))

    def test_counting(self):
        self.assertEqual(bit.peak(4,3),F(256,27))
        for e in range(-11,11):
            z=F(2)**e
            self.assertEqual(bit.floor_ratio(z),e)
            self.assertEqual(bit.floor_ratio(z*F(46,47)),e-1)
        self.assertEqual(bit.ceil_bits(32),5)
        self.assertEqual(bit.ceil_bits(33),6)
        for L,r,a,b in [(6,2,F(0),F(1)),(7,3,F(0),F(1))]:
            self.assertEqual(bit.information_floor(L,r,a,b)[0],bit.ceil_bits(comb(L,r)))

    def test_labeled_flags(self):
        L,r=6,3
        a,b=F(1,6),F(1,2)
        # Both blocks have a half. The two decorations still distinguish them.
        _,pop,good,_=bit.upper(L,r,a,b)
        Y=set(permutations((0,0,0,1,2,3)))
        self.assertEqual(pop,len(Y))
        self.assertEqual(good,len([y for y in Y if 2 in y[:r] and 3 in y[r:] and 1 in y[r:]]))

    def test_hypergeometric(self):
        L,r=7,3
        a,b=F(1,3),F(1,2)
        _,N,G,_=bit.upper(L,r,a,b)
        self.assertEqual((N,G),(comb(L,3),comb(r,1)*comb(L-r,2)))
        for S in combinations(range(L),r):
            Y=[w for w in product((0,1),repeat=L)
               if sum(w)==3 and sum(w[j] for j in S)==1]
            self.assertEqual(len(Y),G)
            for j in range(L):
                exp=F(sum(y[j] for y in Y),G)
                self.assertEqual(exp,a if j in S else b)


if __name__=='__main__':
    unittest.main()
