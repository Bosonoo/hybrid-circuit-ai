"""Controls and tamper tests. These do not read trained model data."""
from fractions import Fraction as F
from itertools import product
from math import isqrt
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefloor_math as s
import scorefloor_verify as v
import scorefield_math as old
from test_scorefield import problem, B, unit


def canonical(n=16, floor=1, basis=None):
    return s.Floor(problem(B, basis), n, [floor]*4)


def check(test, case, expected):
    actual = s.compute(case())
    test.assertEqual(actual["met"], 1)
    test.assertLessEqual(actual["lower"], expected*s.GRID)
    test.assertGreaterEqual(actual["upper"], expected*s.GRID)
    test.assertEqual(actual, s.compute(case(), reverse=True))
    test.assertLessEqual(v.audit(case(), actual), actual["splits"])
    return actual


class Controls(unittest.TestCase):
    def test_sign(self):
        for x, a, f, e in product(range(-3, 4), range(-2, 3), range(1, 9), range(1, 9)):
            result = s.sign(x, a, f, e)
            self.assertEqual(result >= 0, v.nonnegative(x, a, f, e))
            self.assertEqual(result == 0, x*x*e == a*a*f and x*a <= 0)

    def test_constrained_rayleigh(self):
        rng = Random(733)
        for trial in range(100):
            x = [[rng.randrange(-5, 6) for _ in s.I] for _ in s.I]
            g = [[old.dot(a, b)+int(i == j) for j, b in enumerate(x)] for i, a in enumerate(x)]
            b = [rng.randrange(6) for _ in s.I]
            n, d = s.rayleigh(g, b)
            def test(num):
                return v.copositive([[num*g[i][j]-d*b[i]*b[j] for j in s.I] for i in s.I])
            self.assertTrue(test(n))
            self.assertFalse(test(n-1))

    def test_tetrahedron(self):
        # At fixed t >= m, ||x||^2 <= 11 (t-m)^2 with equality at a vertex.
        # m=1, N=15 gives t=2. m=2, N=20 gives t=3.
        row = check(self, lambda:canonical(15), F(4, 15))
        check(self, lambda:canonical(20, 2), F(9, 20))
        self.assertGreater(row["lower"]*12, s.GRID)
        self.assertFalse(row["upper"] == s.GRID)

    def test_irrational(self):
        # N = 16 gives t = (11 + sqrt(181))/12.
        lo = F(isqrt(181*10**32), 10**16)
        row = check(self, canonical, ((11+lo)/12)**2/16)
        self.assertLessEqual(((11+lo+F(1,10**16))/12)**2/16*s.GRID, row["upper"])

    def test_changed_basis(self):
        h = [[1, -1, 0, 0],[0, -4, 0, 0],[1, 0, 2, 0]]
        check(self, lambda:canonical(15, 1, h), F(4, 15))

    def test_orthogonal(self):
        # A useful check on norm scaling. Every ray realizes the same
        # support. A zero split cap is allowed to give a loose lower bound.
        factory = lambda:s.Floor(problem([[0, 0, 0, 1]]), 25, [4])
        f = factory()
        a = s.compute(f, cap=0)
        self.assertLessEqual(a["lower"]*25, 16*s.GRID)
        self.assertEqual(a["upper"]*25, 16*s.GRID)
        self.assertEqual(v.audit(factory(), a), 0)
        r = f.node((3, 4, 0))
        self.assertEqual(r.top, 15*s.UNIT)
        with self.assertRaises(AssertionError):
            v.certify(f, r.v, r._replace(floor=r.floor+1))
        with self.assertRaises(AssertionError):
            v.audit(factory(), dict(a, upper=a["upper"]-1))
        with self.assertRaises(AssertionError):
            v.audit(factory(), dict(a, lower=a["upper"], met=1))

    def test_inside(self):
        f = lambda:s.Floor(problem([[1, 1, 0, 1]]), 4, [1])
        check(self, f, F(0))

    def test_nonuniform(self):
        # Four orthogonal competitors completely outside the span
        # yield comparable weakest and profile decisions.
        raw = [[0]*3 + list(r) for r in unit(4)]
        for m, value in [([1]*4, 4), ([1, 2, 3, 4], 30)]:
            a = s.Floor(problem(raw), 50, m)
            atom = a.node((1,-1,2))
            v.certify(a, atom.v, atom)
            self.assertLessEqual(abs(atom.upper*50-value*s.GRID), 50)
            _, alias = a.projection(atom.v, F(4, 7), 0)
            self.assertEqual(alias, 15)

    def test_stops(self):
        with self.assertRaises(old.Rank):
            problem([[0, 0, 0, 1]]*2)
        with self.assertRaises(s.Unresolved):
            s.Floor(problem([[0, 0, 0, 1]]), 1, [1]).node((1, 1, 1))
        with self.assertRaises(AssertionError):
            canonical(15, 0)

    def test_strictly_negative_support(self):
        # One requested x-coordinate must dominate the state, so the
        # opposite direction gives negative support but remains feasible.
        a = s.Floor(problem([[2,0,0,1]]), 1, [2])
        r = a.node((-1,0,0))
        self.assertEqual((r.floor, r.top, r.upper), (0, 0, s.GRID))
        v.certify(a, r.v, r)


if __name__ == "__main__":
    unittest.main()
