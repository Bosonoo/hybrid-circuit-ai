"""Independent checks for TILTSTAIR."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from math import comb, prod
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tiltstair as s


def at(h, z):
    return prod((1+z**i)**m for i, m in enumerate(h))/z**(len(h)-1)


def slope(h, z):
    return sum((i*t*z**i)/(1+z**i) for i, t in enumerate(h))


class TestCosts(unittest.TestCase):
    def test_grid(self):
        for n, d in product(range(1, 6), range(2, 6)):
            a = list(s.grid(n, d))
            self.assertEqual(len(a), comb(n+d, d))
            self.assertEqual(a[::-1], list(s.grid(n, d, True)))

    def test_count(self):
        for h in s.grid(5, 4):
            axes = [k for k, t in enumerate(h) for _ in range(t)]
            direct = sum(sum(i*j for i, j in zip(axes, x)) < 4
                         for x in product([0, 1], repeat=5))
            self.assertEqual(s.ways(h), direct)
            self.assertEqual(s.choose_ways(h), direct)

    def test_strict(self):
        self.assertEqual(s.ways((0, 2, 5)), 3)
        self.assertEqual(s.ways((2, 1, 5)), 8)
        self.assertEqual(s.ways((0, 3, 0, 0, 0)), 8)
        self.assertEqual(s.ways((0, 4, 0, 0, 0)), 15)

    def test_derivative(self):
        for h in [(0, 7, 1), (2, 0, 13), (1, 1, 1, 3, 6), (1, 2, 2, 1, 0, 0, 0, 0, 2)]:
            a, b = [F(x, s.Q) for x in s.stationary(h)]
            self.assertLessEqual(slope(h, a), len(h)-1)
            self.assertGreaterEqual(slope(h, b), len(h)-1)
            self.assertLessEqual(b-a, F(1, s.Q))
            band = s.answer(h)
            for t in (a, (a+b)/2, b):
                self.assertLessEqual(F(band.low, s.Q), at(h, t))
                self.assertGreaterEqual(F(band.high, s.Q), at(h, t))

    def test_starts(self):
        self.assertEqual(s.stationary((0, 6, 0)), (s.Q//2, s.Q//2))
        self.assertEqual(s.stationary((0, 0, 1)), (s.Q, s.Q))
        self.assertEqual(s.answer((0, 0, 1)), (2*s.Q, 2*s.Q))

    def test_actual_law(self):
        # Rationals slightly below the root have positive probability for
        # every word. Compare each cost directly with the expected cost.
        for b in range(4):
            h = s.pattern(10, 15, b)
            z = F(s.stationary(h).low-1, s.Q)
            expected = slope(h, z)
            self.assertLess(expected, 2)
            self.assertGreater(expected, 1)
            costs = [k for k, t in enumerate(h) for _ in range(t)]
            count = sum(sum(i*j for i, j in zip(costs, x)) <= expected
                        for x in product([0, 1], repeat=10))
            self.assertEqual(count, (1 << b)*(h[1]+1))
            self.assertEqual(count, s.ways(h))
            self.assertLessEqual(count, 15)

    def test_face(self):
        for m in (1, 2, 3, 8, 13, 56):
            r = m.bit_length()-1
            n = r+1+8*m
            a, ix, values = s.candidates(n, m)
            self.assertEqual(a, s.face(n, m))
            self.assertEqual(ix, (r,))
            self.assertEqual(len(values), r+1)
            b = s.decimal(a)
            self.assertLessEqual(b.high-b.low, 2)

    def test_nonface(self):
        # 255 non-fair bits, single deviations admitted only on the first 254.
        a, ix, values = s.candidates(255, 255)
        self.assertEqual(ix, (0,))
        self.assertEqual(s.compare(a, values[-1]), 1)
        self.assertEqual(s.compare(a, a), 0)  # overlap, not a proof of equality
        self.assertEqual((a, ix, values), s.candidates(255, 255, True))


if __name__ == "__main__":
    unittest.main()
