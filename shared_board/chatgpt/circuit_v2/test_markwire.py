"""MARKWIRE. Local binary code, lower examples and noise adversaries."""
from fractions import Fraction as F
from pathlib import Path
import itertools as it
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import markwire as m
import markwire_cases as c
import markwire_check as grade
import markwire_extension as extra


class Local(unittest.TestCase):
    def test_later_marks(self):
        for t in range(1,9):
            for w in range(1<<t):
                p=m.code(w,t)
                for j in range(t-1,0,-1):
                    b,p=m.prior(p,j)
                    if b:
                        self.assertTrue(w>>j&1)
                        self.assertEqual(p,m.code(w%(1<<j),j))

    def test_range(self):
        for t,d in it.product(range(1,10),range(1,8)):
            N=1<<(t-1)
            alphabet={m.code(w,t) for w in range(1<<t)}
            self.assertEqual(alphabet,set(range(N+1)))
            L=m.width(t,d)
            self.assertEqual(len({m.digits(v,d,L) for v in alphabet}),N+1)
            self.assertLess(L**d,N+1)
            self.assertGreaterEqual((L+1)**d,N+1)
            if d==1:
                self.assertEqual(m.safe(t,d,"exact"),F(1,1<<t))

    def test_changing_orders(self):
        # The same end bit can be reached via an earlier contact with
        # someone who has since traded again.
        w,truth=c.build(7,0,[(0,1),(0,4),(1,3),(1,4),(4,3)])
        self.assertEqual(truth,(0,1,1,3,3,4))
        for j in range(1,6):
            q=[h%(1<<(j+1)) for h in w]
            self.assertEqual(grade.integer_local(q,j).index(1),truth[j])
        for tag in ("exact","half","zero"):
            for d in (1,2,3):
                self.assertGreater(grade.scale_test(w,5,d,tag,3),0)

    def test_tight_margin(self):
        r=random.Random(436)
        for t in (1,3,6,12,16):
            w,truth=c.build(8,4,[tuple(r.sample(range(8),2)) for _ in range(t)])
            for tag in ("exact","half","zero"):
                def attack(j,g):
                    return -1 if not j else r.choice((-1,1))
                x,signals,rho=m.listen(w,t,1,tag,attack,F(999999,1000000))
                for i,v in enumerate(w):
                    self.assertEqual(m.from_sums(v,t,[v[0] for v in signals],x,rho),
                                     x*(1 if i==truth[-1] else -1))

    def test_collider(self):
        for j in range(1,7):
            self.assertEqual(grade.endpoint_cases(j),1<<(j-1))

    def test_tiny_ternary(self):
        with self.assertRaises(AssertionError):
            m.greedy(F(1,3),1,F(1,2),4)
        with self.assertRaises(AssertionError):
            m.digits(27,3,2)
        for mutes in (0,1):
            answer=c.example(5,mutes,16)
            self.assertEqual({k[-1] for k in answer},{2,3})

    def test_parity_late_or_early(self):
        h=extra.idle
        for k in (1,2,3,4,6,10):
            for hit in range(1,k+2):
                course=[(0,3) if j==hit or (j>hit and j%2) else (2,4) for j in range(1,k+1)]
                w,_=c.build(6,0,course)
                error=F(49999,50000*(1<<(k-1)))
                y=h.transcript(w,k,[error]*k)
                x=F(1,6)
                history,widths=h.decode(y,x,error)
                for j in range(1,k):
                    u=sum(m.code(v%(1<<j),j) for v in w if v>>j&1)
                    self.assertEqual(history[j-1],u*x)
                    self.assertEqual(widths[j-1],0)
                self.assertEqual(widths[-1],F(49999,100000))

    def test_opener_deleted_at_first_contact(self):
        # At event two a reduced sum of 2 can be opener + empty or two
        # previously marked empties. Literal parity breaks the ambiguity.
        first=(1,2)
        A,_=c.build(7,0,[first,(0,3),(1,2)])
        B,_=c.build(7,0,[first,first,(1,2)])
        def at(w):return sum(m.code(h%4,2) for h in w if h>>2&1)
        self.assertEqual(at(A),at(B))
        self.assertNotEqual(extra.idle.transcript(A,3,[F(0)]*3)[1],
                            extra.idle.transcript(B,3,[F(0)]*3)[1])
        self.assertEqual(extra.idle_test(A,3),8*7*3)
        self.assertEqual(extra.idle_test(B,3),8*7*3)

    def test_colored_vector(self):
        # The fourth symbol and opposite signs at the two digit receipts
        # distinguish the noise radius from the scaled unit.
        for d,v in ((1,0),(1,1),(2,0)):
            self.assertEqual(extra.colored(4,1,[2,2,3,1,3,0,0,1],[(4,1)],d,v),16)
        self.assertEqual(extra.colored(3,3,[0,1,1,0,2,2],[(2,5),(4,2),(1,0)],2,0),12)

    def test_inactive_padding(self):
        for t in range(1,5):
            for a,b in it.combinations(range((1<<(t-1))+1),2):
                extra.pad(t,12,a,b)

    def test_inventory(self):
        for q in (2,3,4):
            for t in range(1,4):
                for a,b in it.combinations(range(q<<(t-1)),2):
                    extra.colors.compete((2,)*(q-1),t,a,b,3)
        with self.assertRaises(AssertionError):
            extra.colors.compete((1,1),2,1,4,0)
        with self.assertRaises(AssertionError):
            extra.colors.compete((1,),1,0,1,0)

    def test_histograms(self):
        for j in (1,2,3):
            edges=list(it.combinations(range(4),2))
            for body in it.product(edges,repeat=j):
                for start in range(4):
                    w,truth=c.build(4,start,body)
                    ans=grade.integer_local(w,j)
                    self.assertEqual(ans.index(1),truth[-1])
                    self.assertEqual(sum(ans),1)


if __name__=="__main__":
    unittest.main()
