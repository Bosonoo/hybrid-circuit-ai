"""Independent permutation checks, artificial responses and threshold ties."""
from collections import defaultdict
from itertools import permutations
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rulepatch_cases as cases
import rulepatch_cover as cover
import rulepatch_grade as grade


def literal(n, edges, groups, success, thresholds, shared):
    a, b = map(len, groups)
    known = dict(zip(edges, range(len(edges)), strict=True))
    hist = np.zeros((len(success), a+1, b+1), np.int64)
    passed = np.zeros(len(shared), np.int64)
    freq = np.zeros((len(edges), len(edges)), np.int64)
    for assignment in permutations(range(n)):
        if any(p not in known for p in enumerate(assignment)):
            continue
        row = {i: known[i, j] for i, j in enumerate(assignment)}
        col = {j: known[i, j] for i, j in enumerate(assignment)}
        for e in row.values():
            for f in col.values():
                freq[e, f] += 1
        good = []
        for r, outcome in enumerate(success):
            x, y = [sum(int(outcome[row[i], col[j]]) for i, j in seq) for seq in groups]
            hist[r, x, y] += 1
            good.append(x >= thresholds[0] and y >= thresholds[1])
        for r, ids in enumerate(shared):
            if all(good[j] for j in ids):
                passed[r] += 1
    return hist, passed, freq


class Tests(unittest.TestCase):
    def test_permanent_and_histogram(self):
        gen = np.random.default_rng(81941)
        for n in range(3, 8):
            edges = [(i, j) for i in range(n) for j in range(n)
                     if i == j or (j != (i+1) % n and gen.random() < .62)]
            gen.shuffle(edges)
            coords = [(i, j) for i in range(n) for j in range(n) if (i, j) not in edges]
            gen.shuffle(coords)
            groups = (coords[::2], coords[1::2])
            s = gen.random((13, len(edges), len(edges))) < .6
            s[0] = False
            s[1] = True
            cuts = [max(1, len(v)//2) for v in groups]
            shared = [(0, 1), (1,), (1, 4, 7), (7, 10, 12)]
            correct = literal(n, edges, groups, s, cuts, shared)
            for direction in (False, True):
                for cap in (1, 7, 131, 2**16):
                    result = cover.enumerate_scores(n, edges, groups, s, cuts, shared, direction, cap)
                    for x, y in zip(correct, result, strict=True):
                        np.testing.assert_array_equal(x, y)

    def test_clean_paired(self):
        g = np.random.default_rng(2419)
        x, y, u, v = g.integers(0, 6, size=(4, 25, 25))
        y[1, 2] = grade.N
        x[2, 3] = grade.N
        wins, eligible = grade.paired(x, y, u, v)
        for i in range(len(x)):
            for j in range(len(x)):
                ok = bool(x[i, j] == u[i, j] and y[i, j] == v[i, j])
                keep = u[i, j] not in (x[i, i], x[j, j]) and v[i, j] not in (y[i, i], y[j, j])
                self.assertEqual(ok, wins[2][i, j])
                self.assertEqual(keep, eligible[i, j])
                self.assertEqual(ok and keep, wins[3][i, j])

    def test_disjoint(self):
        x = np.array([[0, 1], [1, 0]])
        y = np.array([[0, 2], [2, 0]])
        v, _ = grade.paired(x, y, np.array([[0, 0], [1, 1]]), np.array([[2, 2], [3, 3]]))
        self.assertTrue(v[0].any() and v[1].any())
        self.assertFalse(v[2].any() or v[3].any())

    def test_exact_median(self):
        rows = []
        for table, n in grade.COUNTS.items():
            for t in cases.TIMES:
                for i, seed in enumerate(cases.STARTS):
                    for dec in (1, 0):
                        for mask in grade.grid.fixed():
                            h = (n, (n+1)//2, 0)[i] if dec and mask == "physical" else 0
                            tags = grade.naming(table, seed, t, dec, mask)
                            rows.append(dict(**tags, mode="paired", gated=h, passed=h))
        self.assertTrue(all(d["all_ok"] for d in grade.gates(rows)))
        for v in rows:
            if v["table"] == cases.TABLES[0] and v["seed"] == cases.STARTS[1]:
                v["gated"] = 0
        for r in grade.gates(rows):
            self.assertEqual(r["access"], int(r["table"] != cases.TABLES[0]))
            self.assertEqual(r["training"], 1)

    def test_full_geometry_synthetic(self):
        # A perfect symbolic answer function, including the two opposed
        # sets of exceptions, is a software fixture and never evaluated as a fit.
        table = cases.TABLES[1]
        data = {}
        for arm in cases.ARMS:
            rows = sum(cases.decks(table, arm, True), [])
            labels = {(i, j): v for i, j, v in rows}
            y = np.array([v for i, j, v in rows])
            monitor = rows[300:415]
            p = np.array([[labels[i, b] for _, b, _ in monitor] for i, _, _ in monitor])
            self.assertTrue(np.array_equal(p.diagonal(), y[300:415]))
            for seed in cases.STARTS:
                for step in cases.TIMES:
                    for split in grade.grid.fixed():
                        data[table, seed, arm, step, split] = y, p
        out = defaultdict(list)
        grade.analyze(table, data, False, lambda: None, out)
        for row in out["scores"]:
            self.assertEqual(row["x0"], 23)
            self.assertEqual(row["u0"], 277)
            self.assertEqual(row["y0"], 114)
            if row["mode"] != "strict":
                self.assertEqual(row["gated"], 187235)
        for row in out["errors"]:
            self.assertEqual(row["own"], 23*(187235 if row["source"] == "exchange" else 1))
        for row in out["changes"]:
            self.assertEqual(row["lost"]+row["repaired"], 0)
        for row in out["shared"]:
            self.assertEqual(row["all_three"], 187235)
        self.assertTrue(any(q["eligible"] < q["observations"] for q in out["cuts"]))
        self.assertTrue(any(q["eligible"] == q["observations"] for q in out["cuts"]))


if __name__ == "__main__":
    unittest.main()
