"""Precision checks and public replay for ROWLOAD."""
from fractions import Fraction as F
from pathlib import Path
import unittest
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import foothold_lp as lp
import rowload as rl
import rowload_proof as p
import rowload_grade as g
from test_readcone import two


class RowProof(unittest.TestCase):
    def test_enclosure(self):
        rng = np.random.default_rng(4207)
        for i in range(20):
            z = rng.dirichlet(np.ones(27), size=(2, 7)).astype("f")
            z[0, 1, 1] = np.float32(2.**(-112))
            b = z.reshape(2, -1)
            y = np.array([i % 2, 26, 26, 26, 26, 26, 26])
            # Recompute *exact* rational margins and all crossings.
            d = [[12*(F(float(z[j, k, y[k]]))-F(float(z[j, k, a])))
                  for j in range(2)] for k in range(2) for a in range(27) if a != y[k]]
            v = two(d)
            low, high = p.directed(b, y)
            for t, row in enumerate(d):
                for j, entry in enumerate(row):
                    self.assertLessEqual(F(int(low[t, j]), p.SCALE), entry)
                    self.assertGreaterEqual(F(int(high[t, j]), p.SCALE), entry)
            a, c, *_ = lp.solve(d)
            l, u = p.enclose((low, high), a, c)
            self.assertTrue(F(l, p.UNIT) <= v <= F(u, p.UNIT))

    def test_equal_cut_and_zero(self):
        self.assertFalse(p.measured_rate(.75, 25))
        self.assertTrue(p.measured_rate(np.float32(.7499), 25))
        self.assertTrue(p.measured_rate(0., 75))
        self.assertFalse(p.measured_rate(1., 0))
        self.assertRaises(ValueError, p.weights, np.array([0., 0.]))
        self.assertRaises(ValueError, p.weights, np.array([-.1, 1.1]))
        self.assertRaises(ValueError, p.directed, np.zeros((1, 189)), np.full(7, 26))
        self.assertRaises(ValueError, p.directed, np.zeros((1, 189), "f"), np.zeros(7, int))

    def test_corrupt_bounds(self):
        a = np.zeros((3, 2), np.int64)
        self.assertRaises(ValueError, p.enclose, (a, a-1), [.5, .5], [0., 1., 0.])
        self.assertRaises(ValueError, p.enclose, (a, a), [.5, .5], [0., 1.])
        self.assertRaises(ArithmeticError, p.enclose, (a, a+p.SCALE), [.5, .5], [0., 1., 0.])

    def test_public_study(self):
        t = {k: g.read(k) for k in ("fits", "trials", "histories", "trace")}
        scores = g.stats(t)
        for key, data in scores.items():
            rl.csv_file(data, rl.rc.DATA / f"rowload_{key}_001.csv")
        self.assertEqual(len(t["histories"]), 576)
        self.assertEqual(len(t["trials"]), 1728)
        self.assertEqual(len(t["fits"]), 6)
        t["histories"][0]["lower25"] = "4"
        self.assertRaises(AssertionError, g.stats, t)


if __name__ == "__main__":
    unittest.main()
