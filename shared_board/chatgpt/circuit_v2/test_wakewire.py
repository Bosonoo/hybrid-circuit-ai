"""Elementary checks of the large population expansions and the stopping boundary."""
from fractions import Fraction as F
from math import comb, prod
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import wakewire as w
import wakewire_opt as a
import wakewire_proof as p
import wakewire_verify as r


class Rules(unittest.TestCase):
    def test_empty_and_one(self):
        self.assertEqual(w.third(0,0),0)
        self.assertEqual(w.third(1,0),0)
        self.assertEqual(w.play(1,((1,),(1,)),0,False),(2,0))

    def test_repeat(self):
        u=((1,2),(1,2))
        self.assertEqual(w.play(2,u,0,False),(0,2))
        self.assertEqual(w.play(2,u,2,False),(2,2))
        self.assertEqual(w.third(2,2),0)
        self.assertEqual(w.third(2,0),-4)

    def test_three(self):
        self.assertEqual(w.third(3,3,True),4)
        self.assertEqual(w.third(3,2),-8)
        self.assertEqual(w.third(3,3),-4)
        self.assertEqual(w.third(3,0),-24)
        for m in range(1,10):
            q=F(m,10)
            d=a.opt(3,q)
            self.assertEqual(d[:4],r.free_arcs(3,q))
            self.assertEqual(d[-1][2,1],q<=F(1,2))

    def test_upper_charges(self):
        for k in range(3,35):
            for old in range(k):
                recent=k-1-old
                for high in set((recent,max(0,recent-1))):
                    charge=8*(high+comb(high,2)+comb(old,2)+old*recent)
                    self.assertGreaterEqual(charge,4*(k-1)*(k-2))
            for b in range(2,k+1):
                common=8*(k-2)+4*comb(k-1,2)+16*comb(k-2,2)
                added=4 if b==k else 8+16*(k-b-1)
                self.assertEqual(2*k*(k-1)-common-added,w.third(k,b))

    def test_permutation(self):
        # First all distinct. Then date one shares an endpoint with dates two and three.
        self.assertEqual(p.exchange((1,1,2,2,4,4)),(1,0,3,2,5,4))
        self.assertEqual(p.exchange((3,5,2,4)),(3,2,0,1))

    def test_coincident_calendar(self):
        for k in range(1,5):
            bins=list(r.strings(k,2*k-2))
            for n in (2,3,8,12):
                total=sum(prod(n-i for i in range(max(c)+1)) for c in bins)
                self.assertEqual(total,(n*(n-1))**k)

    def test_intervals(self):
        for k in range(2,13):
            for m in range(10):
                for q in (F(1,29),F(1,2),F(11,13),F(1)):
                    value=a.continue_gain(k,m,q)
                    self.assertLessEqual(value,a.continue_gain(k,m+1,q))
                    self.assertGreaterEqual(value,a.continue_gain(k+1,m,q))
                    direct=sum(comb(m,n)*q**n*(1-q)**(m-n)
                        *(w.regret(k+n,k)-w.regret(k+n,k+1 if n else 0))
                        for n in range(m+1))
                    self.assertEqual(value,direct)

    def test_cut(self):
        for t in range(2,9):
            for q in (F(1,19),F(1,2),F(4,5),F(1)):
                cost,s=a.chain(t,q)
                self.assertEqual(cost,a.backward(t,q))
                for (j,m),v in s.items():
                    if v and m:self.assertTrue(s[j+1,m-1])

    def test_projected_scores(self):
        for k in range(1,6):
            for d,m,s,j,c in w.shapes(k):
                for t in (False,True):
                    for b in (0,k):
                        data=[(a,i) for a in c for i in (0,1)]
                        u=[w.rank(a,i,b,t) for a,i in data]
                        v=[r.rank(sum(1<<x for x in a),i,b,t) for a,i in data]
                        rank=lambda x:[sorted(set(x)).index(y)for y in x]
                        self.assertEqual(rank(u),rank(v))


if __name__=="__main__":unittest.main()
