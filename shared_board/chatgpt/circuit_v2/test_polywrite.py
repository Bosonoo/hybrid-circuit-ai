"""Analytical examples and independent exact-rational tests of POLYWRITE."""
from fractions import Fraction as F
from itertools import product, combinations
import random
import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import polywrite as pw


def xs(matrix):
    """Dual interval breakpoints for two inequalities, any number of rows."""
    yield F(0)
    yield F(1)
    for (a, b), (c, d) in combinations(matrix, 2):
        denom = (a-b)-(c-d)
        if denom:
            x = F(d-b, denom)
            if 0 < x < 1:
                yield x


def projection(m, p):
    return max(a*p+b*(1-p) for a, b in m)


def value(m):
    return min(projection(m, p) for p in xs(m))


def assigned(m, caps, choices):
    return [(a-f*(a-u), b-f*(b-v))
            for (a, b), f, (u, v) in zip(m, caps, choices)]


class Robustness(unittest.TestCase):
    def test_all_extremes_and_interior(self):
        r = random.Random(80371)
        for size in (1, 2, 3, 4):
            for _ in range(12):
                m = [(r.randrange(-3, 5), r.randrange(-3, 5)) for _ in range(size)]
                caps = [F(r.randrange(5), 4) for _ in range(size)]
                atoms = [(r.randrange(-3, 5), r.randrange(-3, 5)) for _ in range(2)]
                common = [value(assigned(m, caps, [z]*size)) for z in atoms]
                extremes = [value(assigned(m, caps, vec)) for vec in product(atoms, repeat=size)]
                self.assertEqual(min(common), min(extremes))
                opt = min([value(m), *common])
                for vec in product((None, *atoms), repeat=size):
                    state = [v if v is not None else old for v, old in zip(vec, m)]
                    self.assertLessEqual(opt, value(assigned(m, caps, state)))
                c = [u*F(r.randrange(4), 3) for u in caps]
                mid = tuple(F(a+b, 2) for a, b in zip(*atoms))
                self.assertLessEqual(opt, value(assigned(m, c, [mid]*size)))

    def test_critical_fractions(self):
        # All values are exact rationals. This oracle does not call a simplex solver.
        r = random.Random(6951)
        for _ in range(100):
            m = [(1, 1)] + [(r.randrange(-3, 5), r.randrange(-3, 5)) for _ in range(3)]
            h = (r.randrange(1, 6), r.randrange(-3, 5))
            # The ratio is monotone or constant on each open interval.
            ratio = max((p*h[0]+(1-p)*h[1])/projection(m, p) for p in xs(m))
            exact = pw.UNIT/(1+ratio)
            d = np.array(m).T.astype(np.float64)
            b = (d*pw.SCALE).astype(np.int64)
            lo, hi, *_ = pw.solve_radius(d, (b, b), pw.UNIT, np.asarray(h, dtype=np.int64))
            self.assertTrue(lo <= exact <= hi)

    def test_rival_family(self):
        for n in (1, 2, 4, 8, 16, 26):
            # e = 1/32 is admissible since e <= 1/n for each n.
            eps = F(1, 32)
            d = float(pw.G*eps)*np.eye(n)
            harm = pw.G*np.eye(n, dtype=np.int64)
            carry = np.full(n, .625, dtype=np.float32)
            b = (d*pw.SCALE).astype(np.int64)
            exact = pw.UNIT*eps*pw.G/n
            z = pw.probe(d, (b, b), carry, harm, int(exact), int(exact)+1)
            for label, critical in [("adapt", eps/(1+eps)), ("fixed", eps/(n+eps))]:
                self.assertTrue(z[label+"_l"] <= critical*pw.UNIT <= z[label+"_h"])
            self.assertLessEqual(z["blind_l"], z["after_h"])

    def test_absent_harm(self):
        d = np.eye(2)
        h = np.array([0, -1], dtype=np.int64)
        self.assertEqual(pw.solve_radius(d, (), 1, h)[:2], (pw.UNIT, pw.UNIT))
        with self.assertRaises(ValueError):
            pw.radius_box((h, h), h, 0, h, h)

    def test_carry_interval(self):
        d = np.array([[7, -2], [-1, 3]], dtype=np.int64)
        z = d*pw.SCALE
        harm = np.array([12, -12], dtype=np.int64)
        for val in (1, 0, .9, .23, .001, 2**-130):
            c = np.full(2, val, dtype=np.float32)
            l, h = pw.postbounds((z, z), c, harm)
            weight = F(float(c[0]))
            for i, j in product(range(2), repeat=2):
                true = pw.SCALE*(int(d[i, j])*weight-int(harm[i])*(1-weight))
                self.assertTrue(int(l[i, j]) <= true <= int(h[i, j]))

    def test_different_dictionaries(self):
        # Intersecting dictionaries would discard the two private, harmful options.
        # Columns of the common alternative are both (2,2), value 2.
        common = (2, 2)
        allowed = [[common, (1, -1)], [common, (-1, 1)]]
        self.assertEqual(value([common, common]), F(2))
        self.assertEqual(min(value(m) for m in product(*allowed)), F(0))


if __name__ == "__main__":
    unittest.main()
