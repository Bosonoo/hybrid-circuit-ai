"""Reference comparisons for independent donor reuse."""
import itertools
import unittest
from unittest.mock import patch
import numpy as np
import freedonor_core as opt
import freedonor_grade as grade


def brute(a, d, e):
    return min(sum(int(a[i, j]) for i in x for j in y)
               for x in itertools.product(*d) for y in itertools.product(*e))


def grouping(rng, sizes):
    indices = rng.permutation(sum(sizes))
    return list(np.split(indices, np.cumsum(sizes[:-1])))


class Minimize(unittest.TestCase):
    def test_dominance_and_buckets(self):
        gen = np.random.default_rng(24719)
        for _ in range(50):
            a = gen.integers(0, 2, (9, 8), dtype=np.int16)
            d = grouping(gen, [1, 3, 3, 2])
            e = grouping(gen, [3, 3, 2])
            lo, val, x, y, count, m, digest = opt.solve(a, d, e)
            exact = brute(a, d, e)
            self.assertEqual((lo, val, count, m), (exact, exact, 1, 0))
            self.assertEqual(opt.value(a, x, y), exact)
            self.assertEqual((lo, val), opt.solve(a.T, e, d)[:2])
            self.assertEqual(opt.solve(a, d, e)[-1], digest)

    def test_float_cost_rejected(self):
        with self.assertRaises(AssertionError):
            opt.solve(np.array([[.7]]), [[0]], [[0]])

    def test_duplicate_label(self):
        with self.assertRaises(AssertionError):
            opt.solve(np.ones((3, 2)), [[0, 1], [1]], [[0, 1]])

    def test_equivalent_labels(self):
        for fill in (0, 1):
            a = np.full((6, 4), fill)
            left = [[4, 1, 3], [2, 0, 5]]
            right = [[3, 1], [0, 2]]
            self.assertEqual(opt.solve(a, left, right)[:4], (4*fill, 4*fill, [1, 0], [1, 0]))

    def test_diffusion_at_fixed_value(self):
        gen = np.random.default_rng(34753)
        for _ in range(32):
            a = gen.integers(0, 2, (7, 6), dtype=np.int32)
            d = grouping(gen, [3, 2, 2])
            e = grouping(gen, [2, 2, 2])
            _, graph = opt.factors(a, d, e)
            lo, res, (_, _, _), c = opt.balanced(a, d, e, graph, 7)
            values = opt.conditional(c, d, e)
            exact = brute(a, d, e)
            self.assertLessEqual(lo, exact)
            self.assertGreaterEqual(res[0], exact)
            for i, (bounds, labs) in enumerate(zip(values, d+e, strict=True)):
                for limit, label in zip(bounds, labs, strict=True):
                    q = d+e
                    q[i] = [label]
                    actual = brute(a, q[:len(d)], q[len(d):])
                    self.assertLessEqual(int(limit), actual*opt.SCALE)

    def test_frustrated_square(self):
        a = np.block([[np.eye(2), np.eye(2)], [np.eye(2), 1-np.eye(2)]])
        d = [[0, 1], [2, 3]]
        with patch.object(opt, "LIMIT", 1):
            lo, upper = opt.solve(a, d, d, max_nodes=1)[:2]
            self.assertEqual((lo, upper), (0, 1))
            self.assertEqual(opt.solve(a, d, d, max_nodes=14)[:2], (1, 1))

    def test_bounds_on_pruned_search(self):
        gen = np.random.default_rng(534)
        visited = False
        with patch.object(opt, "LIMIT", 1):
            for _ in range(54):
                a = gen.integers(0, 2, (9, 9), dtype=np.int16)
                d = grouping(gen, [3, 2, 2, 2])
                e = grouping(gen, [1, 2, 3, 3])
                goal = brute(a, d, e)
                for limit in (1, 2, 400):
                    lo, val, _, _, n, m, _ = opt.solve(a, d, e, limit, 3)
                    self.assertLessEqual(n+m, limit)
                    self.assertLessEqual(lo, goal)
                    self.assertGreaterEqual(val, goal)
                    if limit == 400:
                        self.assertEqual(lo, val)
                    visited |= n+m > 1
        self.assertTrue(visited)

    def test_direct_assignment(self):
        p, m, r = grade.fc.decks(193051, "permute", final=True)
        z = np.random.default_rng(581).integers(0, 24, size=(len(m), len(m)))
        for targets in (p, r):
            for how in grade.EXTRA:
                a, d, e = grade.build(m, targets, z, how)
                left, right = [int(x[0]) for x in d], [int(y[-1]) for y in e]
                rc = grade.gl.code([m[i][1] for i in left])
                cc = grade.gl.code([m[j][0] for j in right])
                pc, rr, used = grade.check(p, m, r, z, rc, cc)
                hits = pc if targets is p else rr
                want = hits if how == "min" else len(targets)-hits
                self.assertEqual(used, len(set(left+right)))
                self.assertEqual(opt.value(a, left, right), want)

    def test_conjunction(self):
        g = dict(p_min_lo=225, p_min_hi=232, r_max_lo=10, r_max_hi=17)
        self.assertEqual(grade.joint(g, 225, 17, True)[2], "pass")
        g["r_max_hi"] += 1
        self.assertEqual(grade.joint(g, 225, 17, True)[2], "open")
        g["r_max_lo"] = 18
        self.assertEqual(grade.joint(g, 225, 17, True)[2], "counter")
        g["p_min_lo"] = 175
        self.assertEqual(grade.joint(g, 225, 17, True)[2], "counter")
