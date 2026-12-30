"""Independent exact examples and generated checks for READCONE and ROWLOAD."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import foothold_lp as lp
import readcone as rc
import rowload as rl


def two(d):
    """Exact rational optimum for a mixture of two rows.

    Minima of lines are piecewise affine. Check endpoints and every crossing.
    """
    lines = [(F(a)-F(b), F(b)) for a, b in d]
    xs = {F(0), F(1)}
    for (a, b), (c, e) in combinations(lines, 2):
        if a != c and 0 < (e-b)/(a-c) < 1:
            xs.add((e-b)/(a-c))
    return max(min(a*x+b for a, b in lines) for x in xs)


class TestBounds(unittest.TestCase):
    def test_joint(self):
        # Target AA then stop. Valid row distributions, no negative entries.
        z = np.zeros((32, 7, 27))
        z[:, 2:, 26] = 1
        z[0, :2, :2] = [[.75, .25], [0, 1]]
        z[1:, :2, :2] = [[0, 1], [.75, .25]]
        d = lp.margin_matrix(z.reshape(32, -1), np.array([0, 0, 26, 26, 26, 26, 26]))
        self.assertEqual(two(d[:, :2]), -3)
        q, p, l, h, _ = lp.solve(d)
        self.assertTrue(-3.00000001 < l <= h < -2.99999999)
        self.assertAlmostEqual(q[0], .5)
        self.assertEqual([two(a[:, :2]) for a in np.split(d, 3)], [6, 6, 12])
        self.assertRaises(ValueError, lp.certificate, d, q*.8, p)

    def test_sharp(self):
        for m in (F(1, 9), F(1, 2), F(1)):
            for h in (F(1, 5), F(1, 2), F(1)):
                r = rc.replacement(m, -h, F(1), F(0))
                self.assertEqual((1-r)*m-r, -h)
                if r < 1:
                    self.assertEqual(rl.mass(m, -h, r, 0, 1), 0)
                else:
                    self.assertRaises(ValueError, rl.mass, m, -h, r, 0, 1)
                self.assertGreater(rl.mass(m, -h, r/2, 0, 1), 0)

    def test_edge_cases(self):
        # Retaining no mass on one row can make the optimum zero.
        self.assertEqual(two([(1, -1)]), 1)
        self.assertEqual(two([(0, -1)]), 0)
        self.assertEqual(rc.sign(dict(lower=1e-5, upper=1e-5), 1e-5), 0)
        self.assertEqual(rc.sign(dict(lower=-1e-5, upper=-1e-5), 1e-5), 0)
        self.assertRaises(ValueError, rc.replacement, -.1, -.1)
        self.assertRaises(ValueError, rl.mass, 2, -2, 1)
        self.assertEqual(rl.packing([], .25), 0)
        self.assertEqual(rl.packing([(12, -6)]*3, .50, 0), 3)
        self.assertEqual(rl.packing([(12, -6)]*3, .75, 0), 0)
        self.assertEqual(rl.packing([(12, -6)]*3, .75, .01), 0)

    def test_positive_carry(self):
        rng = np.random.default_rng(20261230)
        for _ in range(60):
            # Independent rational check for signed margins before and after.
            x = rng.integers(-9, 10, (5, 2)).tolist()
            c = [F(int(u), 10) for u in rng.integers(1, 11, 2)]
            y = [[a*c[0], b*c[1]] for a, b in x]
            u, v = two(x), two(y)
            self.assertEqual((u > 0, u < 0), (v > 0, v < 0))
            for a, value in [(x, u), (y, v)]:
                _, _, lo, hi, _ = lp.solve(a)
                self.assertLessEqual(lo-1e-9, float(value))
                self.assertGreaterEqual(hi+1e-9, float(value))
        # A frozen query can fail under pure gain even when an adjusted one wins.
        d = np.array([[1., -1.], [-.25, 1.]])
        q = np.array([.6, .4])
        c = np.array([.1, 1.])
        self.assertGreater(min(d @ q), 0)
        self.assertLess(min((d*c) @ q), 0)
        self.assertGreater(min((d*c) @ lp.weights(q/c)), 0)

    def test_packing(self):
        # Probe nontrivial correlated, inhomogeneous writes in a small alphabet.
        rng = np.random.default_rng(50331)
        examined = 0
        for _ in range(64):
            old = .45*rng.dirichlet(np.ones(4), 5)
            old[:, :3] += np.eye(3)[[0, 1, 2, 0, 1]]*.55
            add = rng.dirichlet(np.array([.5, .5, .5, 5.]), 5)
            rate = rng.integers(0, 101, 5)/100.
            new = old*(1-rate[:, None])+add*rate[:, None]
            def payoff(x, t):
                return 12*(x[:, t:t+1]-np.delete(x, t, axis=1)).T
            pairs = []
            for t in range(3):
                low = lp.solve(payoff(old, t))[2]
                high = lp.solve(payoff(new, t))[3]
                if low > 1e-5 and high < -1e-5:
                    self.assertLessEqual(rc.replacement(low, high), max(rate)+1e-8)
                    pairs.append((low, high))
                    examined += 1
            for x in rl.CUTS:
                self.assertLessEqual(rl.packing(pairs, x/100), sum(rate > x/100))
        self.assertGreater(examined, 0)

    def test_input_and_join(self):
        self.assertRaises(ValueError, rc.checked, b"bad", "foothold_bounds")
        self.assertRaises(AssertionError, rc.index, [{"x": 1}]*2, "x")
        rc.verify_metadata()
        t = rc.records()
        rc.regrade(t)
        a = rc.analyze(t)
        self.assertEqual(len(a["edges"]), 108)
        self.assertEqual(len(a["pairs"]), 27)
        self.assertEqual(len(a["checks"]), 27)
        self.assertEqual(len(a["misses"]), 81)


if __name__ == "__main__":
    unittest.main()
