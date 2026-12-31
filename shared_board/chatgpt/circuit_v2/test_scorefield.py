"""SCOREFIELD. Synthetic control geometries. No trained models or scores."""
from fractions import Fraction as F
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorefield_verify as v
import scorefield_math as m
from test_scorehull import B, unit, times


def problem(rows, basis=None):
    h = [r+[0]*(len(rows[0])-3) for r in unit(3)] if basis is None else basis
    return m.Sector(times(h, h), times(rows, h), times(rows, rows))


def evaluate(rows, solution, basis=None, budget=2048):
    w = problem(rows, basis)
    ans = m.angular_interval(w, cap=budget)
    assert ans["met"] and ans["lower"] <= solution*m.GRID <= ans["upper"], ans
    assert v.audit(problem(rows, basis), ans) <= ans["splits"]
    assert m.angular_interval(problem(rows, basis), cap=budget, reverse=True) == ans
    return ans


class Bounds(unittest.TestCase):
    def test_all_faces(self):
        evaluate(B, F(1, 12))
        evaluate([r[:3]+[i] for r, i in zip(B, (1, 2, 3, 1))], F(1, 50))

    def test_more_rivals(self):
        # First four inequalities from the previous tetrahedron, extra
        # condition u - x_1 - x_2 - x_3 >= 0 with fifth coordinate u.
        # Put t=1. At fixed sum s, maximum squared norm in the span
        # is (s+2)^2+2. Optimal u=max(s,0). For -3<=s<=0 choose s=0.
        # For 0<=s<=1 differentiate to get 2s^2+5s-2=0.
        extra = [x+[0] for x in B]+[[-1, -1, -1, 0, 1]]
        a = (41**.5-5)/4
        tau = (1+a*a)/(1+a*a+(a+2)**2+2)
        self.assertGreater(tau, 1/12)
        evaluate(extra, tau)

    def test_change_of_basis(self):
        h = [[5,0,0,0],[3,-2,1,0],[0,4,4,0]]
        b = [[(i+1)*z for z in row] for i, row in enumerate(B)]
        evaluate(b, F(1,12), h)

    def test_singular_and_unconstrained(self):
        with self.assertRaises(m.Rank):
            problem(B+[B[1]])
        evaluate([[1,0,0,1]], F(0))
        with self.assertRaises(m.Rank):
            problem(B, [B[0]]*3)

    def test_simplex(self):
        self.assertTrue(v.copositive(unit(3)))
        self.assertTrue(v.copositive([[2,-1,-1],[-1,2,-1],[-1,-1,2]]))
        self.assertFalse(v.copositive([[3,-2,-2],[-2,3,-2],[-2,-2,3]]))
        self.assertFalse(v.copositive([[1,-2,0],[-2,1,0],[0,0,0]]))

    def test_budget_and_falsification(self):
        r = m.angular_interval(problem(B), cap=0)
        self.assertEqual(r["met"], 0)
        self.assertEqual(v.audit(problem(B), r), 0)
        with self.assertRaises(AssertionError):
            v.audit(problem(B), r | dict(lower=r["upper"], met=1))
        with self.assertRaises(AssertionError):
            v.audit(problem(B), r | dict(upper=r["upper"]-1))

    def test_all_classes(self):
        import scorefield as f
        rng = Random(721)
        rows = [[rng.randrange(-9000, 9000) for _ in range(32)] for _ in range(23)]
        edges = {f"x{i}_{j}": sum((x-y)**2 for x, y in zip(rows[i], rows[j]))
                 for i in range(23) for j in range(i+1, 23)}
        for j in (0, 7, 22):
            contrasts = [[x-y for x, y in zip(rows[j], rival)]
                         for k, rival in enumerate(rows) if k != j]
            self.assertEqual(f.gram(edges, j), times(contrasts, contrasts))
        candidate = f.interval(dict(lower=0, upper=m.GRID), dict(D="1/2"),
                               dict(lo=f.a.UNIT//4, hi=f.a.UNIT//4))
        self.assertEqual(candidate["tau"], (F(1, 4), F(1, 2)))
        self.assertEqual(candidate["multiple"], (F(1), F(2)))

    def test_secondary_projection(self):
        # Force the one-coordinate and block solvers on overlapping rows.
        rng = Random(34)
        rows = [rng.choices(range(-5, 6), k=8) for _ in range(7)]
        geo = problem(rows)
        for _ in range(35):
            point = tuple(rng.randint(-11, 11) for _ in range(3))
            d, x, _ = geo.fallback(point)
            e, y, _ = geo.project(point)
            self.assertEqual([F(t, d) for t in x], [F(t, e) for t in y])


if __name__ == "__main__":
    unittest.main()
