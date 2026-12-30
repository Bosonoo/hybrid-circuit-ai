"""SECONDWIRE. Local ambiguity, exact stopping values and pivot switches."""
from fractions import Fraction as F
from pathlib import Path
import unittest
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import secondwire as s
import secondwire_opt as v
import secondwire_cases as c
import secondwire_verify as alt
import shoalwire_flags as mix


class Tests(unittest.TestCase):
    def test_disjoint(self):
        cols=((1,),(1,),(2,),(2,))
        self.assertEqual(s.survive(2,cols,0),{2,3})
        self.assertEqual(s.survive(2,((1,2),(1,),(2,)),0),{1,2})
        self.assertEqual(s.survive(2,((1,2),(1,2)),0),{0,1})

    def test_cases(self):
        for k in range(2,6):
            for b in [0,*range(3,k+1)]:
                excess=sum(s.cost(k,b).values())-2*k*(k-1)+s.w.third(k,k)
                self.assertEqual(excess,s.candidate(k,b))
                for d,m,y,o,cols in s.w.shapes(k):
                    losses=2+2*(y=="repeat")-len(s.survive(k,cols,b))
                    self.assertEqual(losses,c.cost_code(k,b,d,y,o))
                    path=[j for t in range(1,k+1)for j,r in enumerate(cols)if t in r]
                    self.assertEqual(alt.assess(path,b),2+2*(y=="repeat")-losses)

    def test_definition(self):
        for k in range(3,19):
            for b in [0,*range(3,k+1)]:
                self.assertEqual(s.candidate(k,b),4+s.w.regret(k-1,b-1 if b else 0))

    def test_delta(self):
        q=F(1,5)
        run,offer=v.dynamic(q)
        self.assertEqual(offer(2),(F(52,25),F(40,25)))
        self.assertEqual(v.delta(2,q),F(-12,25))
        self.assertEqual(v.tree(4,q),F(72,625))
        self.assertEqual(v.choose([1,1,0,1],run,offer),(2,3,4))
        self.assertEqual(v.choose([1,1,1,1],run,offer),(2,3,8))
        self.assertEqual(v.choose([1,1,0,0],run,offer),(2,0,0))

    def test_asymptotic(self):
        for q in map(F,("1/10","1/4","1/2","9/10")):
            l,m,d=v.proof_cut(q)
            self.assertGreater(d,0)
            for span in [m,2*m]:
                self.assertGreaterEqual(v.delta(span,q),d)

    def test_changes(self):
        q=F(1,20)
        d,l,m,z=v.certified(q)
        self.assertEqual([i for i,a in enumerate(d)if a<0],[*range(2,15),*range(25,41)])
        self.assertGreaterEqual(m,41)

    def test_correlated(self):
        mix.correlated()
        self.assertEqual(mix.price((F(1),F(1),F(1,5),F(1,5))),(F(8,5),F(52,25)))

    def test_small(self):
        for q in map(F,("0","1/5","1/2","7/9","1")):
            run,offer=v.dynamic(q)
            for t in range(1,7):
                self.assertEqual(v.tree(t,q),v.exhaustive(t,q,run,offer,False))
                self.assertEqual(mix.price((q,)*t)[0],v.tree(t,q))
                self.assertEqual(mix.parts((q,)*t),offer(t))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Keep assertions")
    unittest.main()
