"""Small independent tests of the TILTPRISM certificates."""
from fractions import Fraction as F
from itertools import product
from math import prod, comb
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiltprism as t


def expand(types, hist):
    return [[j for j, count in enumerate(v) for _ in range(count)]
            for v, m in zip(types, hist) for _ in range(m)]


def actual_cost(letters, y):
    return sum(sum(a*y**a for a in row)/sum(y**a for a in row) for row in letters)


def objective(letters, y, d):
    return prod(sum(y**a for a in row) for row in letters)/y**d


class TestPrism(unittest.TestCase):
    def test_direct(self):
        for q, d in ((3,3), (4,2), (5,2), (3,1)):
            a = t.site_types(q, d)
            self.assertEqual(len(a), comb(q+d-1, d))
            for h in t.parts(3, len(a)):
                sites = [v for v, cnt in zip(a, h) for _ in range(cnt)]
                truth = sum(sum(p) < d for p in product(*expand(a, h)))
                self.assertEqual(t.strict(sites), truth)
                self.assertEqual(t.strict2(sites), truth)
                b = t.box_of(a, h)
                if b is not None:
                    self.assertEqual(t.volume(b), truth)

    def test_order(self):
        for n in (0, 1, 3, 8):
            for q in (1, 3, 5, 7):
                z = list(t.parts(n, q))
                self.assertEqual(len(set(z)), comb(n+q-1, q-1))
                self.assertEqual(z[::-1], list(t.parts(n, q, True)))

    def test_derivative_and_value(self):
        for q, d in ((3,3), (4,2), (5,2), (3,1)):
            a = t.site_types(q, d)
            for h in (tuple([1]*len(a)), tuple(i%4 for i in range(len(a))),
                      tuple(1+(i%5) for i in range(len(a))), tuple([7]+[0]*(len(a)-1))):
                z = expand(a, h)
                l, r = [F(x, t.P) for x in t.stationary(a, h)]
                self.assertLessEqual(actual_cost(z, l), d)
                self.assertTrue(actual_cost(z, r) >= d or l == r == 1)
                for k in (0, 1, 4, 7, 8):
                    y = F(k, 8)
                    sign = t.side(int(y*t.P), t.terms(a, h), d)
                    val = actual_cost(z, y)-d
                    self.assertEqual((val>0, val<0), (sign>0, sign<0))
                v = t.score(a, h)
                for y in (l, (l+r)/2, r):
                    self.assertTrue(F(v.low, t.P) <= objective(z, y, d) <= F(v.high, t.P))
                self.assertEqual(v, t.score(a, h, True))

    def test_genuine_product(self):
        for q, d in ((3,3), (4,2), (5,2), (3,1)):
            a = t.site_types(q, d)
            h = tuple([3]+[0]*(len(a)-3)+[1, 1])
            x = expand(a, h)
            y = F(t.stationary(a, h).low-1, t.P)
            mean = actual_cost(x, y)
            self.assertTrue(d-1 < mean < d)
            true_size = sum(sum(p) <= mean for p in product(*x))
            sites = [v for v, m in zip(a, h) for _ in range(m)]
            self.assertEqual(true_size, t.strict(sites))

    def test_power(self):
        for q in (3, 4, 5):
            a = t.site_types(q, 1)
            for d in (3, 4, 7):
                h = (d, *([0]*(q-2)), 2)
                exact = F(q*q*(q-1)*d**d, (d-1)**(d-1))
                v = t.score(a, h)
                self.assertTrue(F(v.low, t.P) <= exact <= F(v.high, t.P))

    def test_lookup(self):
        for q in (3,4,5):
            b = t.Boxes(q, 6)
            c = t.Boxes(q, 6, True)
            self.assertEqual(b.equal, c.equal)
            self.assertEqual(b.allowed, c.allowed)
            self.assertEqual(b.compression, c.compression)
            for m in range(1, q**4, 5):
                best = t.best([(v,h) for h, v in b.index.items() if t.volume(h) <= m])
                self.assertEqual(b.at(m), best)

    def test_upper_boundary(self):
        a = t.site_types(3, 1)
        self.assertEqual(t.stationary(a, (1,0,0)), (t.P,t.P))
        self.assertEqual(t.stationary(a, (2,0,0)), (t.P//2,t.P//2))
        self.assertEqual(t.score(a, (0,0,3)), (27*t.P,27*t.P))

    def test_cap(self):
        for q in (3,4,5):
            for j in range(1,150):
                self.assertEqual(t.log_floor(q**j, q), j)
                self.assertEqual(t.log_floor(q**j-1, q), j-1)
        for n, cases in t.extended().items():
            self.assertTrue(all(n-t.log_floor(m,3) >= 4 for m in cases))


if __name__ == "__main__":
    unittest.main()
