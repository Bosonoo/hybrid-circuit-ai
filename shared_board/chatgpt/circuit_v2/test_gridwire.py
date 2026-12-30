"""GRIDWIRE. Small regressions independent of the table totals."""
from fractions import Fraction as F
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import gridwire as g
import gridwire_check as check
import gridwire_edge as e
import markwire_cases as c


class Grid(unittest.TestCase):
    def test_packing(self):
        for T in range(1,10):
            for m in range(1,8):
                q=(1<<(T-1))+1
                p=g.channels(q,m)
                self.assertTrue(p**m<q<=(p+1)**m)
        self.assertEqual(g.channels(9,2),2)

    def test_augment(self):
        self.assertEqual(g.match(((0,1),(0,))),(1,0))
        with self.assertRaises(AssertionError):
            g.match(((0,),(0,)))

    def test_center(self):
        cfg=g.plan(4,2)
        self.assertEqual(len(set(cfg.books[-1].digit)),9)
        self.assertEqual(cfg.p,2)
        self.assertEqual(set(cfg.books[-1].digit),set(itertools.product(range(3),repeat=2)))
        check.profile(cfg)

    def test_three_flags(self):
        for cfg in (g.plan(4,2),g.plan(5,3),g.plan(4,1,2,1),g.plan(6,3,3,1)):
            check.profile(cfg)
            for b in cfg.books[:-1]:
                f=[int(i%cfg.q==cfg.B) for i in range(len(b.digit))]
                seen=set()
                for i,j in itertools.combinations_with_replacement(range(len(f)),2):
                    if f[i]+f[j]>1:continue
                    xy=tuple(a+c for a,c in zip(b.digit[i],b.digit[j],strict=True))
                    seen.add((xy,f[i]+f[j]))
                self.assertEqual(len(seen),len({a for a,b in seen}))

    def test_equal_prefix(self):
        cfg=g.plan(4,2)
        for a,b in itertools.product(range(32),repeat=2):
            for j in range(1,5):
                if a%(2<<j)==b%(2<<j):
                    self.assertEqual(g.send(cfg,j,a),g.send(cfg,j,b))

    def test_ambiguity(self):
        # Two different histories give the singleton the same final label.
        cfg=g.plan(4,2)
        left,right=((0,1),(3,4),(1,2),(0,2)),((1,4),(0,4),(1,0),(0,2))
        hits=[]
        for pairs in (left,right):
            words,_=c.build(5,0,pairs)
            x,y=g.transmission(cfg,words,lambda j,z:0,F(1,2))
            z=g.combine(cfg,y,x,1,F(1,2))
            hits.append(z[-1])
            check.inspect(cfg,words,c.forward(words,4),2)
        self.assertNotEqual(*hits)
        self.assertEqual(len(set(cfg.books[-1].digit[1::2])),1)

    def test_implicit_zero(self):
        # Exact arithmetic should survive an enormous inactive background.
        T=4
        w,_=c.build(5,0,[(3,1),(0,1),(0,4),(4,0)])
        for m in (1,3):
            for var in (0,1):
                a=e.simulate(w,T-1,m,var,lambda i,j:F(1),10**45)
                self.assertEqual([int(z>0) for z in a],list(c.forward(w,T)[-1]))
                self.assertEqual(len({abs(z) for z in a}),1)

    def test_sign_corners(self):
        for w,truth in check.scenes(3,1,1,False):
            for env in itertools.product((-1,1),repeat=6):
                def noise(j,d):
                    return env[(j-1)*2+d]
                for var in (0,1):
                    a=e.simulate(w,2,2,var,noise)
                    self.assertEqual([int(z>0) for z in a],list(truth[-1]))

    def test_mixed(self):
        for b,s,t,idle in ((2,1,3,0),(3,0,4,1),(3,1,4,1)):
            group=list(check.scenes(t,b,s,False))
            q=check.strict(t,2,b,s,idle,group,[0,2])
            self.assertGreater(q["scores"],0)

    def test_zero_numerator(self):
        # An all-zero integer numerator previously produced a float.
        out=e.simulate((1,2,2,4,4,0),1,1,0,lambda j,z:-1)
        self.assertEqual(out,[F(1,36)]+[-F(1,36)]*5)
        self.assertTrue(all(isinstance(x,F) for x in out))

    def test_first_boundary(self):
        x=F(1,5)
        for idle in (0,1):
            z=g.plan(1,2,1,1,idle)
            a,b=c.build(5,0,[(0,2)])[0],c.build(5,0,[(1,2)])[0]
            si=lambda w:tuple(sum(r)*x for r in zip(*(g.send(z,1,v) for v in w)))
            for p,q in zip(si(a),si(b),strict=True):
                self.assertLessEqual(abs(p-q),2*x*z.radius)
            self.assertEqual(a[2],b[2])


if __name__=="__main__":
    unittest.main()
