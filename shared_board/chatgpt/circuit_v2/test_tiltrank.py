"""Independent small enumeration tests for TILTRANK."""
from fractions import Fraction as F
from itertools import product, combinations
from math import prod, log
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tiltrank as t


class Rank(unittest.TestCase):
    def test_palettes(self):
        for q in (2,3,4):
            rows=sorted(set(tuple(sorted(seq,reverse=True)) for seq in
                            product(range(9),repeat=q) if sum(seq)==8))
            self.assertEqual(rows,t.palette(q))

    def test_direct_counts(self):
        for q in (2,3,4):
            for a,b in product(t.palette(q),repeat=2):
                for rev in (True,False):
                    L,M,z,k=t.integer_count((a,b),rev)
                    weights=[u*v for u,v in product(a,b) if u*v]
                    target=prod(w**w for w in weights)
                    self.assertEqual((L**8,k),(target,len(weights)))
                    self.assertEqual(M,sum(w**64>=target for w in weights))
                    self.assertEqual(z,sum(w**64==target for w in weights))

    def test_ties_at_boundary(self):
        # Four copies with probability 1/4 of a different letter.
        # Threshold includes all four single deviations.
        _,M,z,k=t.integer_count([(6,2)]*4)
        self.assertEqual((M,z,k),(5,4,16))
        _,M,z,k=t.integer_count([(6,2)]*3+[(7,1)])
        self.assertEqual((M,z,k),(1,0,16))

    def test_ratio_reference(self):
        for mu in t.BASES:
            for a,b in product(t.palette(3),repeat=2):
                A,Q,p,ties=t.reference_count((a,b),mu)
                ratios=[(F(a[i]*b[j],mu[i]*mu[j]),mu[i]*mu[j],a[i]*b[j])
                        for i,j in product(range(3),repeat=2)]
                e=prod(u**m for u,w,m in ratios if m)
                self.assertEqual(A**8,e)
                self.assertEqual(64*p,sum(w for u,w,m in ratios if u**64>=e))
                self.assertEqual(64*ties,sum(w for u,w,m in ratios if u**64==e))
                self.assertTrue(1<Q<=8)
                self.assertEqual((A,Q,p,ties),t.reference_count((a,b),mu,True))

    def test_reference_coincides(self):
        for base in t.BASES:
            A,Q,p,ties=t.reference_count([base]*4,base)
            self.assertEqual((A,Q,p,ties),(1,F(8,5),1,1))

    def test_cap(self):
        a,b=t.word_case(2,4,False)
        self.assertEqual((a,b),t.word_case(2,4,True))
        self.assertEqual(b[0]["result"],"equal")
        last=b[-1]
        # Compute the best entropy even allowing permutations with repetition.
        best=max(sum(-u/8*log(u/8) for site in sites for u in site if u)
                 for sites in product(t.palette(2),repeat=4)
                 if t.integer_count(sites)[1]==1)
        self.assertLessEqual(last["source_lo"],best*10**6)
        self.assertLessEqual(best*10**6,last["source_hi"])

    def test_approach(self):
        for Q in (F(3,2),F(2),F(3),F(256)):
            for j in (1,2,3,12,1000):
                a=t.approach(Q,j,False)
                self.assertEqual(a,t.approach(Q,j,True)[::-1])
                if j*(Q-1)<=Q:
                    self.assertEqual(a[-1]["limit_hi"],0)
                self.assertGreater(a[0]["gap_lo"],a[-1]["gap_hi"])

    def test_dependence(self):
        self.assertEqual(t.dependent(3)["result"],"fails")
        self.assertEqual(t.dependent(2)["result"],"holds")

    def test_lower_marginals_can_also_match(self):
        # 7 bits, three parity conditions. The high set has 16 strings.
        weights={}
        for v in product(range(2),repeat=7):
            parity=0
            for j,val in enumerate(v,1):
                if val:
                    parity^=j
            weights[v]=1+int(parity==0)
        self.assertEqual(sum(w==2 for w in weights.values()),16)
        N=sum(weights.values())
        self.assertEqual(N,144)
        for I in combinations(range(7),3):
            for val in product(range(2),repeat=3):
                self.assertEqual(sum(w for v,w in weights.items()
                                     if tuple(v[i] for i in I)==val),N//8)
        # exp(H) / 16 = 9 / 2^(2/9), greater than B_2(3).
        self.assertGreater(F(9,1)**9,4*t.exponent(2,3)**9)


if __name__=="__main__":
    unittest.main()
