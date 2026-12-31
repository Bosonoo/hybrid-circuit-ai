"""SCOREHULL proof checks with small integer examples. No array package."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorehull as h


def times(a, b):
    return [[sum(u*v for u, v in zip(row, col, strict=True)) for col in b] for row in a]


def unit(d):
    return [[int(i == j) for i in range(d)] for j in range(d)]


B = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [-1, -1, -1, 1]]


def projection(a):
    """Classical exact Gram-Schmidt, without determinants or Gram inverses."""
    def dot(x, y):
        return sum(i*j for i, j in zip(x, y, strict=True))
    residuals = []
    for v in a:
        x = list(v)
        for r in residuals:
            t = F(dot(v, r), dot(r, r))
            x = [u-t*w for u, w in zip(x, r, strict=True)]
        if not any(x) and len(residuals) < 3:
            return None
        residuals.append(x)
    if not any(a[-1]):
        return None
    return F(dot(x, x), dot(a[-1], a[-1]))


class Exact(unittest.TestCase):
    def test_tight(self):
        self.assertEqual(h.minor_weights(B), (1, 1, 1, 1))
        self.assertEqual(h.bound(unit(4), times(B, B), B), 1)

    def test_strict_and_scaling(self):
        # h=e1+2e4+3e5, v is proportional to e4, H spans first three axes.
        x = unit(5)[:3]+[[1, 0, 0, 2, 3]]
        y = [r+[0] for r in B]
        for scales in ([1]*4, [1, 20, 13, 97]):
            u = [[s*a for a in row] for row, s in zip(x, scales, strict=True)]
            v = [[97*a for a in row] for row in y]
            self.assertEqual(h.gap(times(u, u)), F(13, 14))
            self.assertEqual(h.bound(times(u, u), times(v, v), times(v, u)), F(4, 14))

    def test_both_outcomes(self):
        for backward in (False, True):
            self.assertFalse(h.s.signed([row[:3] for row in B], backward)[0])
            for rows in combinations(B, 3):
                self.assertTrue(h.s.signed([row[:3] for row in rows], backward)[0])
        x = B[:3] + [B[2]]
        self.assertIsNone(h.bound(unit(4), times(x, x), x))
        self.assertEqual(h.minor_weights([B[0]]*4), (0,)*4)

    def test_inconsistent_blocks(self):
        with self.assertRaises(AssertionError):
            h.bound(unit(4), unit(4), B)
        self.assertFalse(h.psd([[0, 1], [1, 1]]))
        self.assertFalse(h.psd([[2, 3], [3, 4]]))
        self.assertFalse(h.psd([[0, 0], [0, -1]]))

    def test_degenerate(self):
        for x in [unit(3) + [[0]*3], unit(2)*2]:
            self.assertIsNone(h.gap(times(x, x)))
        x = unit(3) + [[3, -2, 5]]
        self.assertEqual(h.gap(times(x, x)), 0)
        self.assertTrue(h.psd([[0, 0], [0, 1]]))

    def test_direct(self):
        rng = Random(31313)
        for d in range(2, 11):
            for _ in range(20):
                a = [[rng.randint(-5, 5) for _ in range(d)] for _ in range(4)]
                self.assertEqual(h.gap(times(a, a)), projection(a))

    def test_median(self):
        def row(value):
            return dict(L=value, D=value, ratio="1", old=0, free=0, exact5=1,
                        support=4, certified=1)
        x = h.summarize((0, 0, "a", "b"), [row("1/17"), row("1/15")])
        self.assertEqual(x["D_mid"], "16/255")
        self.assertEqual(x["ratio_high"], "1")
        self.assertEqual(x["other_mid"], "NA")


if __name__ == "__main__":
    unittest.main()
