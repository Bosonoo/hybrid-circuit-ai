"""Independent checks for SMOOTHWIRE. No tensors or stored model parameters."""
import itertools as it
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import smoothwire as v
import smoothwire_search as s


class Smooth(unittest.TestCase):
    def test_coverage(self):
        for t in range(1,5):
            n=4
            direct=Counter()
            legs=tuple(it.combinations(range(n),2))
            for owner in range(n):
                for pairs in it.product(legs, repeat=t):
                    data=[int(i==owner) for i in range(n)]
                    sites=list(range(n))
                    for j,(a,b) in enumerate(pairs,1):
                        sites[a],sites[b]=sites[b],sites[a]
                        data[a]+=2**j
                        data[b]+=2**j
                    key=tuple(sorted(q for q in data if q))
                    self.assertEqual(v.holder(data,t),sites.index(owner))
                    direct[key]+=1
            self.assertEqual(set(direct),{w for w in v.roster(t) if len(w)<=n})
            self.assertEqual(sum(direct.values()),n*comb(n,2)**t)

    def test_permute(self):
        for w in ((0,3,4,6,0),(10,0,2,13,4,0),(6,6,1,0)):
            for q in (w,w[::-1],w[1:]+w[:1]):
                v.compare(q,max(w).bit_length()-1)

    def test_pair_repeated(self):
        for k in range(1,13):
            w=(2**(k+1)-1,2**(k+1)-2)
            v.compare(w,k)
            self.assertEqual(v.holder(w,k),k%2)
            v.compare(w+(0,)*5,k)

    def test_distances(self):
        for t in range(1,5):
            for w in v.roster(t):
                h=v.holder(w,t)
                v.gap(v.score(w,t),h)
                v.gap(v.score(w+(0,),t),h)
                old=tuple(a[h] for a in v.literal(w,t))
                new=tuple(a[h+2] for a in v.literal(2*(0,)+w,t))
                r=Fraction(len(w),len(w)+2)
                self.assertEqual(new,(old[0]*r**((t+1)//2),old[1]*r**(t//2)))

    def test_bits(self):
        for r in range(1,5):
            for kind in ("short","even","long"):
                a=v.alternating(r,kind,False)
                self.assertEqual(a,v.alternating(r,kind,True))
                self.assertEqual(a["worlds"],2**r)
                self.assertEqual(a["zero"],2**r-1)

    def test_moment(self):
        # Independent check of degree cancellation, with local record counts.
        for r in (2,3,4):
            weights=Counter()
            for b in it.product((0,1),repeat=r):
                w=v.local(r,"even",b)
                for j in range(r):
                    for m in it.product(w,repeat=j):
                        weights[m]+=(-1)**sum(b)
            self.assertFalse(any(weights.values()))

    def test_certificate(self):
        for t in range(1,5):
            rec=s.attempt(t,t//2)
            self.assertEqual(rec["certificate"],1)
            self.assertEqual(rec["errors"],0)
        self.assertEqual(s.attempt(2,0)["certificate"],0)

    def test_basis(self):
        self.assertEqual(s.wordspec((1,1,2),2),{():1,(1,):2,(2,):1,(1,1):1,(1,2):2})


if __name__=="__main__":
    unittest.main()
