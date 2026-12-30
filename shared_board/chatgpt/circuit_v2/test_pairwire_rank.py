"""Edge cases for the two analytic extensions of PAIRWIRE."""
import sys
from pathlib import Path
import unittest
from fractions import Fraction as Q
from itertools import product,permutations
import math

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwire_rank as rank
import pairwire_order as order


class Result(unittest.TestCase):
    def test_extreme(self):
        # With a single possible weight the two analyses agree.
        for n in range(4,37):
            self.assertEqual(Q(*rank.gap(1,1,1,1,n-4,True)),Q(2,n))
            self.assertEqual(order.limit(n,Q(1)),Q(2,n))

    def test_n4(self):
        # Fifth weight irrelevant.
        self.assertEqual(rank.grid(4,7,False)["den"],5)
        self.assertEqual(rank.grid(4,7,True)["best"],4)
        self.assertEqual(order.limit(4,Q(7)),Q(7,8))

    def test_choices(self):
        self.assertEqual(rank.branch(4,8,8,1,1),1)
        self.assertEqual(rank.branch(100,8,8,1,1),0)

    def test_complements(self):
        for x,y in permutations((2,3,6),2):
            self.assertEqual(Q(*rank.gap(5,6,x,y,4,True)),Q(*rank.gap(6,5,y,x,4,True)))

    def test_intermediate(self):
        row=rank.grid(12,4,False)
        self.assertEqual((row["best"],row["den"],row["exact"]),(113,323,0))

    def test_lengths(self):
        self.assertEqual([order.count(n) for n in (4,5,6,7,10,11,20,21,35,36)],
                         [4,4,4,5,5,6,6,7,7,8])
        for n in range(6,150):
            self.assertLessEqual(order.count(n),n-2)
        for d in range(2,15):
            self.assertEqual(order.count(math.comb(d,d//2)),d)

    def test_heavy_threshold(self):
        for n,r in product((4,6,12,128,4096),(Q(100001,100000),Q(10**5),Q(5,3))):
            a,b=order.compare(n,r)
            self.assertTrue(0<a<b<1)

    def test_receiver(self):
        # Every opposite pair for n=6, independently count its possibilities.
        n=6
        p,q=order.small(n,Q(3,2),*order.schedule(n))
        self.assertEqual(p,n*(n-1)**2*(n-2))
        self.assertEqual(q,p)

    def test_order_necessity(self):
        # If condition (2) is dropped, a relaxed cover with 3 columns exists
        # at four sites. It cannot pass the actual two-set bound.
        masks,full=order.needed(4)
        cover=0
        for a,b in ((0,3),(4,4),(8,8)):
            current=0
            for j,(i,p,z) in enumerate(permutations(range(4),3)):
                w,=set(range(4))-{i,p,z}
                if a>>i&1 or b>>w&1:
                    continue
                if a>>p&1 or b>>z&1:
                    current|=1<<(2*j)
                if a>>p&1 or b>>p&1:
                    current|=2<<(2*j)
            self.assertIn(current,masks)
            cover|=current
        self.assertEqual(cover&int("01"*24,2),int("01"*24,2))
        self.assertNotEqual(cover,full)


if __name__=="__main__":
    unittest.main()
