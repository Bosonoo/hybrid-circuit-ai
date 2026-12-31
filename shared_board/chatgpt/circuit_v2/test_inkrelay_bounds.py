"""Finite oracles and negative controls for the INKRELAY extrema."""
import itertools
import random
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkrelay_bounds as b


def brute(rows):
    n = len(rows[0])
    return max(sum(row[d] == i for i, d in enumerate(p) for row in rows)
               for p in itertools.permutations(range(n)))


class Bounds(unittest.TestCase):
    def test_all_outputs(self):
        for n in range(1, 5):
            for row in itertools.product(range(-1, n), repeat=n):
                q, perm = b.local(row)
                self.assertEqual(q, brute([row]))
                self.assertEqual(sum(row[d] == i for i, d in enumerate(perm)), q)

    def test_lexical_failures(self):
        for t in (-1, -2, -3):
            self.assertEqual(b.assess([[t] * 23], [0])[0], (0, 0, 0, 0))
        z, _, _ = b.assess([[-1, 0, -3, 0], [-3, 0, 2, -1]], [2, 2])
        self.assertEqual(z, (1, 3, 3, 3))

    def test_independent(self):
        rng = random.Random(581216)
        for n in range(2, 7):
            for trial in range(25):
                m = rng.randrange(1, 13)
                rows = [[rng.randrange(-3, n) for _ in range(n)] for _ in range(m)]
                svc = [rng.randrange(n) for _ in rows]
                (direct, common, per, upper), _, _ = b.assess(rows, svc)
                self.assertEqual(direct, sum(row[j] == j for row in rows for j in range(n)))
                self.assertEqual(upper, sum(brute([row]) for row in rows))
                self.assertEqual(common, brute(rows))
                self.assertEqual(per, sum(brute([r for k, r in enumerate(rows) if svc[k] == s])
                                          for s in set(svc)))

    def test_three_different_ceilings(self):
        same, rev = [0, 1, 2], [1, 2, 0]
        rows = [same, rev, rev, rev, [2, 0, 1]]
        self.assertEqual(b.assess(rows, [0, 1, 1, 1, 0])[0], (3, 9, 12, 15))

    def test_tied_and_sparse(self):
        n = 23
        for a in (0, 100, 10**33):
            m = [[a] * n for _ in range(n)]
            self.assertEqual(b.assignment(m)[0], n * a)
        xs = [[(i + s) % n for i in range(n)] for s in range(n)]
        self.assertEqual(b.assess(xs, list(range(n)))[0], (n, n, n * n, n * n))

    def test_wrong_certificate(self):
        m = [[1, 4], [0, 2]]
        val, perm, left, right = b.assignment(m)
        self.assertEqual(val, 4)
        for a in [(val, [1, 1], left, right), (val + 1, perm, left, right),
                  (val, perm, [-1, 0], [0, 5]), (val, perm, [4, 1], [-1, 0])]:
            with self.assertRaises(AssertionError):
                b.verify(m, a)

    def test_independent_matrices(self):
        rng = random.Random(303219)
        for n in range(1, 8):
            for size in [2, 10, 1000]:
                w = [[rng.randrange(size) for j in range(n)] for i in range(n)]
                best = max(sum(w[i][d] for i, d in enumerate(q))
                           for q in itertools.permutations(range(n)))
                self.assertEqual(b.assignment(w)[0], best)
                self.assertEqual(b.assignment(list(zip(*w)))[0], best)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
