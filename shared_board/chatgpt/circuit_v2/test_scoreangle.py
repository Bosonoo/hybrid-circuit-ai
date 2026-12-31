"""SCOREANGLE. Known angles, strict limits, perturbations and degeneracy."""
from fractions import Fraction as F
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scoreangle as a
import scoreangle_verify as z
from test_scorehull import B, unit, times


def terms(labels, x, b):
    ids = {i: j for i, j in enumerate(labels)}
    return {f"r{i}": ids[i] for i in ids} | {
        f"x{ids[i]}_{j}": y for i, v in enumerate(times(b, x)) for j, y in enumerate(v)
    } | {f"{k}{i}{j}": g[i][j] for k, g in [("g", times(x, x)), ("b", times(b, b))]
         for i, j in a.h.TRI}


def point(x, b):
    row = terms([8, 6, 2, 17], x, b)
    d = dict(table=0, seed=0, arm="fake", panel="toy", j=0, D=a.h.gap(times(x, x)))
    return row, a.decide(d, row), d["D"]


class Proof(unittest.TestCase):
    def test_tetrahedron(self):
        # At s4=1 the region is s1,s2,s3 >= -1, sum(s)<=1.
        # Vertices (-1,-1,-1) and permutations of (3,-1,-1).
        x, ans, d = point(unit(4), B)
        z.verify(x, ans, d)
        self.assertEqual([ans[f"hi{i}"] for i in range(4)], [a.UNIT//12+1]*3+[a.UNIT//4])
        self.assertEqual(ans["mask"], 7)
        self.assertEqual(ans["lo"], a.UNIT//12)
        self.assertEqual(d, 1)

    def test_orientation_scaling(self):
        # Unique furthest vertex at (6,-2,-3), squared length outside = 1/50.
        b = [r[:-1]+[i] for r, i in zip(B, [1, 2, 3, 1])]
        x, ans, d = point(unit(4), b)
        z.verify(x, ans, d)
        self.assertEqual(ans["mask"], 1)
        self.assertEqual(ans["lo"], a.UNIT//50)
        x2 = [[0,0,4,0],[7,-1,2,0],[0,3,3,0],[0,0,0,5]]
        b2 = [[v*(i+17) for v in r] for i, r in enumerate(b)]
        self.assertEqual(point(x2, b2)[1], ans)

    def test_detect_tamper(self):
        x, ans, d = point(unit(4), B)
        for k in ("lo", "mask", "hi1", "vs1000"):
            with self.assertRaises(AssertionError):
                z.verify(x, ans | {k: ans[k]+1}, d)

    def test_kernel_and_corner(self):
        h = [r+[0] for r in unit(4)]
        extended = [r+[0] for r in B]
        x, ans, d = point(h, extended)
        z.verify(x, ans, d)
        self.assertEqual(ans["mask"], 7)
        self.assertEqual(ans["lo"], a.UNIT//12)
        with self.assertRaises(AssertionError):
            point(unit(4), B[:3]+[B[0]])

    def test_transposed_brackets(self):
        rng = Random(21)
        for _ in range(30):
            m = [[int(i == j)*21+rng.randrange(-4, 5) for j in range(3)] for i in range(3)]
            b = [r+[rng.randrange(4), rng.randrange(5)] for r in m]
            g = unit(3)
            t = times(b, b)
            original, dual = a.face_pencil(m, g, t), z.dual(m, t)
            lo, hi = a.bracket(original)
            self.assertGreaterEqual(z.inertia(F(lo, a.UNIT), dual, g), 0)
            self.assertLessEqual(z.inertia(F(hi, a.UNIT), dual, g), 0)

    def test_threshold(self):
        eye = unit(3)
        q = a.face_pencil(eye, eye, [[1000*x for x in r] for r in eye])
        for k, truth in ((10000, 1), (1000, 0), (100, -1)):
            self.assertEqual(a.sign_at(q, 1, k), truth)
        self.assertEqual(a.bracket((eye, eye)), (a.UNIT, a.UNIT))


if __name__ == "__main__":
    unittest.main()
