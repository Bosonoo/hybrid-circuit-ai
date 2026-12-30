"""Boundary, finite-grid and deliberately broken GAPCURVE certificates."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from gapcurve import at,sh
import gapcurve_exact as e
import gapcurve_proof as chk


def direct(old,new,mu,t):
    """Compare to a complete choice product of direct fixed-t vertices."""
    cols,hs = sh.encode(old,new,2)
    H = tuple(map(max,zip(*hs)))
    candidates = [at(cols,h,t) for h in hs]
    z = max(sh.price((*choices,(mu,)*len(H)),H)[0] for choices in product(*candidates))
    return 1/z


class ClosedForms(unittest.TestCase):
    def test_cap(self):
        stats=e.one_grid()
        self.assertEqual(stats,dict(rows=35,total=7770,valid=3674,decisions=25718,
                                    equal=13736,maximum=F(3,20),at_cap=2))

    def test_single(self):
        runs=0
        for x,y,n in product(range(4),range(1,4),range(1,4)):
            old={i for i in (0,1) if (x>>i)&1}
            active={i for i in (0,1) if (y>>i)&1}
            k=len(old&active)
            harms = [tuple(int(i==j) for i in (0,1)) for j in sorted(active)]
            for m in (F(1,9),F(1,4),F(2,3)):
                bound,u,l,_=e.optimum(n,k,m)
                self.assertEqual(bound,e.score(u,l))
                for t in (u,m,(m+1)/2,F(1)):
                    d=e.make(n,old,active,2,m,t)
                    z=e.frontier(n,k,m,t)
                    self.assertEqual(e.measured(d,harms),(z,z,t))
                    self.assertLessEqual(e.score(t,z),bound)
                    runs += 1
                    if n==3:
                        inferred=direct([(0,)]+[(j+1,) for j in sorted(old)],
                                        [(j+1,) for j in sorted(active)],m,t)
                        self.assertEqual(inferred,z)
        self.assertEqual(runs,432)

    def test_width(self):
        for s in range(1,11):
            v=set(range(s))
            harms=[tuple(int(i==j) for i in v) for j in v]
            for m in (F(1,150),F(1,9),F(1,4),F(1,2),F(1)):
                bound,t,l,_=e.optimum(s,s,m)
                self.assertEqual(bound==F(3,20),s>=3 and m<=F(1,9))
                self.assertEqual(e.measured(e.make(s,v,v,s,m,t),harms),(l,l,t))

    def test_pair(self):
        old,new=((0,0),(1,0),(2,1)),((1,1),(2,1))
        _,hs=sh.encode(old,new,2)
        count=0
        for i in range(1,61):
            t=F(i,60)
            for mu in (t/5,t*F(7,8)):
                m=max(e.two(t),mu)
                self.assertEqual(e.measured(e.pair_bank(t,mu),hs),(m,m,t))
                self.assertEqual(direct(old,new,mu,t),m)
                count+=1
        self.assertEqual(count,120)

    def test_other_endpoint(self):
        for m in (F(1,1000), F(1,4), F(1,2), F(1)):
            bank=((1,2*m-1),(2*m-1,1))
            self.assertEqual(e.measured(bank,[(1,-1),(-1,1)]),(m,m,1))


class Arithmetic(unittest.TestCase):
    def test_tables(self):
        self.assertEqual(chk.check(),(14,93,85))

    def test_malformed(self):
        row = chk.records("gapcurve_extrema")[0]
        for key in ("radical","upper_ppt","a"):
            with self.assertRaises(AssertionError):
                chk.setup(dict(row,**{key:"7"}))

    def test_missing_and_bad_weight(self):
        # These checks use the first branch of the first input.
        raw = chk.records("sourcehull_inputs")[5]
        cols,hs=chk.arrays(*chk.words(raw))
        H=tuple(map(max,zip(*hs)))
        l,r=F(1,2),F(3,5)
        available=[chk.options(chk.simplex(cols,h)[1],l,r) for h in hs]
        rows=chk.groups("paths")[5,l,r]
        chk.interval(3,-1,1,l,r,H,available,rows)
        with self.assertRaises(KeyError):
            chk.interval(3,-1,1,l,r,H,available,rows[:-1])
        rows[1]["weights"]="v1.1"
        with self.assertRaises(AssertionError):
            chk.interval(3,-1,1,l,r,H,available,rows)

    def test_wrong_projection(self):
        h=(1,1)
        rows=[dict(word="0",segment="0")]
        with self.assertRaises(AssertionError):
            chk.demonstrate(3,-1,1,F(1,2),F(3,5),h,0,1,[[(1,1,1,1)]],rows)


if __name__=="__main__":
    unittest.main()
