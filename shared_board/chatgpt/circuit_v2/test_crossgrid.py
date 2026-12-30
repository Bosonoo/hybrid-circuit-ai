"""Independent checks for the two-way rectangle analysis."""
from collections import Counter
import math
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crossgrid as g


class Controls(unittest.TestCase):
    def test_two_donors_do_not_imply_a_rule(self):
        # Exact split recovery is possible for any table, including this
        # arbitrary one, even with every reference answer on the holes wrong.
        n = 7
        truth = np.fromfunction(lambda x, y: (x+y) % n, (n, n), dtype=int)
        learned = truth.copy()
        held = np.eye(n, dtype=bool)
        learned[held] = (truth[held]+1) % n
        state = lambda x, y: ((x, x), (y, y))
        swapped = lambda a, b: learned[a[0][0], b[1][1]]
        for i in range(n):
            for j in range(n):
                k = (i+1) % n
                m = (j+1) % n
                a, b = state(i, k), state(m, j)
                self.assertEqual(swapped(a, b), learned[i, j])
                self.assertEqual(swapped(b, a), learned[m, k])
        self.assertEqual(int((truth[held] == learned[held]).sum()), 0)

    def test_rectangles(self):
        (l, r, u, v), mirror, _ = g.rectangle()
        self.assertEqual(len(set(zip(l, r))), len(u))
        held = v >= g.TRAIN
        self.assertEqual(int(held.sum()), 2*7969)
        self.assertEqual(int((~held).sum()), 20381)
        self.assertTrue((l[mirror[held]] == r[held]).all())
        self.assertEqual(len(set(v[~held])), 300)
        self.assertEqual(len(set(u)), 229)
        for z in (l, r):
            self.assertFalse(((g.TRUTH[z] == g.TRUTH[u]) | (g.TRUTH[z] == g.TRUTH[v])).any())

    def test_weight_and_tie(self):
        t = np.array([0, 0, 1])
        truth = g.TRUTH
        bad = (truth+1) % g.N
        p = np.array([bad[0], bad[0], g.N])
        panel = g.panel(t, p, bad, truth, bad[t], bad[t])
        self.assertEqual(panel["same_ppm"], 500000)
        self.assertEqual(panel["natural_hits"], 2)
        self.assertEqual(panel["wrong_pairs"], 3)
        self.assertEqual(panel["tie"], 1)
        null = np.array([g.N]*len(truth))
        tab = g.panel(t, p, null, truth, bad[t], bad[t])
        self.assertEqual(tab["same_ppm"], 0)
        self.assertEqual(tab["natural_hits"], 0)
        self.assertEqual(g.mean_ppm(np.array([1]), np.array([0])), -1)
        self.assertRaises(ValueError, g.as_codes, "y")

    def test_controls_hold_one_factor(self):
        ids = np.array([g.GRID[a, b] for a, b in [(0, 0), (0, 0), (0, 1), (1, 0)]])
        guesses = np.array([1, 2, 3, 3])
        native = np.zeros(529, int)
        native[ids] = [3, 3, 1, 2]
        d = g.nulls(ids, guesses, np.ones(4, bool), native)
        self.assertEqual(d["row_n"], 2)
        self.assertEqual(d["col_n"], 2)
        self.assertEqual(d["row_null"], 750000)
        self.assertEqual(d["col_null"], 750000)
        self.assertEqual(d["row_own"], 0)

    def test_no_substitution_for_complement(self):
        m = {"both": "abab", "historical": "abba", "requested": "baba"}
        self.assertNotEqual(m["historical"], m["requested"])
        self.assertEqual(m["both"].translate(str.maketrans("ab", "ba")), m["requested"])
        for v in g.src.rows("crossseat_masks"):
            if v["kind"] == "flip_both":
                self.assertEqual(v["partition"].replace(".", ""), "a"*32+"b"*64+"a"*32)

    def test_independent_paired_recount(self):
        # Distinct reconstruction via a direct dictionary over source labels,
        # without the vectorized panel scorer. The conditional denominators vary.
        rows = list(g.src.rows("crossgrid_cells"))
        total = Counter((r["arm"], r["seed"], r["step"], r["panel"]) for r in rows)
        self.assertEqual(len(total), 54)
        self.assertEqual(set(total.values()), {229, 300})
        summary = list(g.src.rows("crossgrid_checks"))
        self.assertEqual(len(summary), 9)
        for e in summary:
            data = [v for v in rows if v["arm"] == e["arm"] and v["seed"] == e["seed"]
                    and v["step"] == "32000"]
            if not data:
                self.fail("missing fit")
            for key, group, col, err in (("practiced_ppm", "Vtrain", "taught", False),
                                         ("held_ppm", "U", "hits", False),
                                         ("same_error_ppm", "U", "agreement", True)):
                ratios = [int(v[col])/int(v["n"]) for v in data
                          if v["panel"] == group and (not err or v["native"] != v["rule"])]
                est = round(1e6*math.fsum(ratios)/len(ratios)) if ratios else -1
                self.assertEqual(est, int(e[key]))


if __name__ == "__main__":
    unittest.main()
