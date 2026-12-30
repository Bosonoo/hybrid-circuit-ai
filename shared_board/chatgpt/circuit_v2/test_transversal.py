"""Small independent permutation checks for TRANSVERSAL."""
from itertools import permutations
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import transversal_cover as c
import transversal_grade as g


class Shared(unittest.TestCase):
    def compare(self, n, edges, flip, cap, seed):
        targets = sorted(set((i, j) for i in range(n) for j in range(n))-set(edges))
        a = len(targets)//2
        split = targets[:a], targets[a:]
        k, d = 5, len(edges)
        rng = np.random.default_rng(seed)
        prescribed = rng.integers(0, n, size=(k, len(targets)))
        rule = prescribed[0].copy()
        replies = rng.integers(0, n+1, size=(k, d, d))
        natural = replies.diagonal(axis1=1, axis2=2)
        args = n, edges, split, prescribed, natural, replies
        hist, pop = c.count_joint(*args, reverse=flip, cap=cap)
        result = c.marginals(*args, rule, hist, pop)
        brute, counts = np.zeros_like(hist), np.zeros_like(pop)
        hits = np.zeros_like(prescribed)
        seen = np.zeros((k, 2, len(targets)), int)
        keep = np.zeros((k, 2, 2), int)
        for p in permutations(range(n)):
            if not all((i, j) in edges for i, j in enumerate(p)):
                continue
            got = np.zeros_like(prescribed)
            for v, (i, j) in enumerate(targets):
                e = edges.index((i, p[i]))
                f = edges.index((p.index(j), j))
                counts[e, f] += 1
                for r in range(k):
                    t = prescribed[r, v]
                    win = int(replies[r, e, f] == t)
                    got[r, v] = win
                    if v < a and natural[r, e] != t and natural[r, f] != t:
                        for q in range(1+int(t != rule[v])):
                            seen[r, q, v] = 1
                            keep[r, q, 0] += 1
                            keep[r, q, 1] += win
            hits += got
            for r in range(k):
                brute[r, sum(got[r, :a]), sum(got[r, a:])] += 1
        np.testing.assert_array_equal(hist, brute)
        np.testing.assert_array_equal(pop, counts)
        for r, row in enumerate(result):
            for panel, start, end in (("p", 0, a), ("r", a, len(targets))):
                vals = hits[r, start:end]
                self.assertEqual(sum(vals == row["matchings"]), row[panel+"_always"])
                self.assertEqual(sum(vals == 0), row[panel+"_never"])
            for q, kind in enumerate(("clean", "except")):
                self.assertEqual(sum(seen[r, q]), row[kind+"_kept"])
                self.assertEqual(keep[r, q, 0], row[kind+"_obs"])
                self.assertEqual(keep[r, q, 1], row[kind+"_hits"])

    def test_many(self):
        for n in (4, 6, 7):
            edges = [(i, j) for i in range(n) for j in range(n) if i != j]
            for flip in (False, True):
                self.compare(n, edges, flip, 53, n+1)

    def test_sparse(self):
        n = 6
        edges = [(i, j) for i in range(n) for j in range(n)
                 if i == j or i == (j+1) % n or i == 3]
        for flip in (False, True):
            self.compare(n, edges, flip, 1, 2)

    def test_degenerate(self):
        self.assertEqual(list(c.blocks(3, [(1, 1), (2, 2)])), [])
        with self.assertRaises(AssertionError):
            list(c.blocks(3, [(1, 1), (1, 1)]))
        n = 8
        self.compare(n, [(i, n-1-i) for i in range(n)], False, 1, 4213)

    def test_thresholds(self):
        hist = np.zeros((301, 115), np.int64)
        for i in range(301):
            for j in range(115):
                hist[i, j] = (i*15+j*11) % 13
        x = c.describe(hist)
        self.assertEqual(x["discordant"], sum(v for (i, j), v in np.ndenumerate(hist)
                                               if 4*i >= 900 and 20*j <= 342))
        self.assertEqual(x["both90"], sum(v for (i, j), v in np.ndenumerate(hist)
                                         if i*10 >= 2700 and j*10 >= 1026))
        self.assertEqual(c.quantile([2, 1, 1], 1, 2), 0)

    def test_table_gate(self):
        rows = []
        for table in g.fc.TABLES:
            n = g.COUNTS[table]
            for seed in g.fc.STARTS:
                for t in g.STEPS:
                    for arm, split, level in (("permute", "physical", 250),
                                              ("permute", "random", 160),
                                              ("permute0", "physical", 130)):
                        rows.append(dict(table=table, seed=seed, step=t, arm=arm, split=split,
                                         matchings=n, p_sum=level*n, discordant=(n+1)//2))
        gate = list(g.compare(rows))
        self.assertEqual(len(gate), 6)
        self.assertTrue(all(row["all_ok"] for row in gate))
        for r in rows:
            if r["seed"] != g.fc.STARTS[0] and r["split"] == "random":
                r["p_sum"] += 1
        self.assertFalse(any(row["all_ok"] for row in g.compare(rows)))


if __name__ == "__main__":
    unittest.main()
