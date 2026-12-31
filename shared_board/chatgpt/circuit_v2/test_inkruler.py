"""Tests of INKRULER on synthetic data. No trained endpoint needed."""
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkruler_opt as solving
import inkruler_verify as check


def compute(w, m, k):
    upper, lower = solving.certificate(w, m, k)
    return check.check(w, m, k, upper, lower)


class Distances(unittest.TestCase):
    def test_square(self):
        w = (0, 2, 2, 1)*2
        m = (1, 9, -9, -1)*2
        self.assertEqual([compute(w, m, k) for k in check.MODES], [0, 0, 4])

    def test_zero(self):
        w = (0,)*8
        for i in range(8):
            self.assertEqual([compute(w, [i]*8, k) for k in check.MODES], [0, 0, 0])

    def test_binary(self):
        for w in product((0, 1), repeat=8):
            # Includes the weak optimization of words without strict lifts.
            # The word test is a separate, necessary step for the empirical data.
            m = [3-5*t for t in w]
            self.assertEqual(compute(w, m, "sign"), compute(w, m, "full"))
            self.assertLessEqual(compute(w, m, "free"), compute(w, m, "sign"))

    def test_twenty(self):
        deps = check.dependencies()
        self.assertEqual(len(deps), 20)
        for d in deps:
            self.assertEqual(compute((0,)*8, [(v > 0)-(v < 0) for v in d], "free"), 1)

    def test_random(self):
        rng = Random(248887)
        for n in (2, 3, 5, 7, 10):
            for _ in range(12):
                w = [rng.randrange(n) for j in range(8)]
                m = [rng.randrange(-10**18, 10**18) for j in range(8)]
                v = [compute(w, m, mode) for mode in check.MODES]
                self.assertEqual(v, sorted(v))

    def test_malformed_bounds(self):
        w = (0, 2, 2, 1)*2
        m = (1, 9, -9, -1)*2
        a, b = solving.certificate(w, m, "full")
        for u, v in [(a, "1"), (a, b+".72x1"), (a+".0", b),
                     ("0"+a[a.index("."):], b), (a, b+".0x0")]:
            with self.assertRaises(AssertionError):
                check.check(w, m, "full", u, v)

    def test_sign(self):
        w = (0, 0, 0, 1)*2
        m = (100, 1, 1, -1)*2
        ans = [compute(w, m, k) for k in check.MODES]
        self.assertEqual(ans, [Fraction(97, 4)]*3)
        m = (1, 1, 1, -100)*2
        ans = [compute(w, m, k) for k in check.MODES]
        self.assertEqual(ans, [Fraction(101, 4), Fraction(99, 2), Fraction(99, 2)])


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    unittest.main()
