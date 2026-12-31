"""Independent counts, derivative signs, enclosures and order controls."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from math import comb, prod
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiltthree as t
from tiltthree import s


class TestThree(unittest.TestCase):
    def test_budgets(self):
        for h in range(1, 20):
            for q in range(1, t.size3(h)+3):
                for b in (0, 3, 100):
                    m = ((q+1) << b)-1
                    v = t.family(3, h+b, m, b)
                    a = max(i for i in range(h+1) if 1+i+comb(i, 2) <= q)
                    self.assertEqual(v[2], a)
                    self.assertEqual(v[4], min(h-a, q-1-a-comb(a, 2)))
                    self.assertLessEqual(s.ways(v), m)
                    self.assertEqual(t.vertex_ways(v), s.ways(v))
                    self.assertEqual(t.family(3, h+b, m, b, True)[4], 0)

    def test_vertices(self):
        for h in range(1, 19):
            grid = list(t.vertices(h))
            self.assertEqual(len(set(grid)), comb(h+3, 3))
            self.assertEqual(grid[::-1], list(t.vertices(h, True)))
            for v in grid:
                self.assertEqual(t.vertex_ways(v), s.ways(v))
                self.assertEqual(t.vertex_ways(v), s.choose_ways(v))

    def test_binary_subsets(self):
        for h in range(1, 8):
            for v in t.vertices(h):
                for b in (0, 2):
                    u = (b, *v[1:])
                    items = [k for k, mult in enumerate(u) for _ in range(mult)]
                    direct = sum(sum(i*j for i, j in zip(bits, items)) < 6
                                 for bits in product((0, 1), repeat=h+b))
                    self.assertEqual(t.vertex_ways(u), direct)

    def test_stationarity(self):
        for v in [(3, 0, 22, 0, 5, 0, 8), (3, 0, 6, 5, 4, 0, 2),
                  (0, 0, 18, 0, 0, 0, 0), (1, 0, 0, 0, 2, 0, 7),
                  (2, 1, 2, 3, 4, 5, 6), (100, 0, 0, 0, 0, 0, 5)]:
            endpoints = [F(i, s.Q) for i in s.stationary(v)]
            a, b = endpoints
            def mean(y):
                return sum(j*mult*y**j/(1+y**j) for j, mult in enumerate(v))
            self.assertLessEqual(mean(a), 6)
            self.assertGreaterEqual(mean(b), 6)
            low, high = s.answer(v)
            for y in (a, b, (a+b)/2):
                value = prod((1+y**j)**mult for j, mult in enumerate(v))/y**6
                self.assertLessEqual(F(low, s.Q), value)
                self.assertGreaterEqual(F(high, s.Q), value)
            self.assertEqual(s.compare(t.score(v), s.answer(v)), 0)

    def test_limit_law(self):
        for v in [(1, 0, 4, 0, 2, 0, 2), (3, 0, 8, 0, 1, 0, 0), (0, 0, 2, 3, 1, 0, 2)]:
            axes = [j for j, mult in enumerate(v) for _ in range(mult)]
            y = F(s.stationary(v).low-1, s.Q)
            mean = sum(j*y**j/(1+y**j) for j in axes)
            self.assertTrue(5 < mean < 6)
            direct = sum(sum(i*j for i, j in zip(bits, axes)) <= mean
                         for bits in product((0, 1), repeat=sum(v)))
            self.assertEqual(direct, t.vertex_ways(v))

    def test_reversal(self):
        for n in (2, 4, 10):
            self.assertEqual(list(s.grid(n, 6))[::-1], list(s.grid(n, 6, True)))
        for n, m in ((9, 15), (12, 31), (40, 236), (110, 29 << 100)):
            for drop in (True, False):
                self.assertEqual(t.candidates(n, m, False, drop), t.candidates(n, m, True, drop))

    def test_free_bits(self):
        v = (0, 0, 6, 3, 2, 0, 4)
        for b in (1, 4, 100):
            w = (b, *v[1:])
            self.assertEqual(t.report(t.score(v), 0), t.report(t.score(w), b))
            self.assertEqual(s.ways(w), s.ways(v) << b)

    def test_cap_set(self):
        special = t.special()
        self.assertEqual(len(special), 30)
        self.assertTrue(set(special) <= set(t.design()))
        for (n, m), (j, extra) in special.items():
            d = n-m.bit_length()+1
            self.assertEqual(m, (4**j-1) << extra)
            self.assertTrue((2*d-1)**2 < 8*4**j < (2*d+1)**2)

    def test_labels_and_overlaps(self):
        self.assertEqual(t.status((1,), s.Band(2, 4), t.Winner(
            s.Band(4, 6), (), ((2,),), 1, 1, ())), "overlap")
        for k in (1, 2, 3):
            self.assertEqual(t.family(k, 19, 1024, 10), (10, 0, 0, 0, 0, 0, 9))


if __name__ == "__main__":
    unittest.main()
