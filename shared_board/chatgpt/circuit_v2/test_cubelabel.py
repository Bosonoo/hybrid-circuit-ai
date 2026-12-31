"""Small constructive checks, including negative controls for the verifier."""
from pathlib import Path
from itertools import combinations
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cubelabel as a
import cubelabel_verify as v
import cubelabel_four as b
import cubelabel_apply as app


class Patterns(unittest.TestCase):
    def test_minimal(self):
        for shape, _ in a.TYPES.values():
            for u in a.symmetries(3):
                obs = [None if shape[u[i]] == "." else int(shape[u[i]]) for i in range(8)]
                self.assertTrue(a.defects(obs))
                for i, c in enumerate(obs):
                    if c is None:
                        continue
                    word = a.name(x if x is not None and j != i else j+11
                                  for j, x in enumerate(obs))
                    self.assertFalse(a.defects(word))
                    self.assertTrue(a.peel(word, 0))

    def test_binary(self):
        ok = sum(not a.defects(tuple((z >> j) & 1 for j in range(8))) for z in range(256))
        self.assertEqual(ok, 104)

    def test_full_worst(self):
        word = "01233210"
        rec = a.certificate(word)
        self.assertEqual(rec["central"], 6)
        self.assertEqual(rec["distance"], 3)
        self.assertEqual(v.realizable(rec, a.cuts(3)).bit_count(), 3)

    def test_missing(self):
        self.assertEqual(app.calculate([0, 1, 1, 0, -1, -1, -1, -1])[:4], (1, 1, 0, 1))
        self.assertEqual(app.calculate([-1]*8)[:4], (1, 0, 0, 0))
        self.assertEqual(app.calculate([1, 5, 5, 3, 4, 1, 3, 4])[:4], (0, 0, 1, 1))

    def test_hits_exact(self):
        for word in ("00011000", "00111100", "01101001", "01233210", "01123023"):
            # For four colours over eight sites any closer word must agree
            # off some smaller deleted set.
            cost = a.certificate(word)["distance"]
            for k in range(cost):
                for X in combinations(range(8), k):
                    self.assertTrue(a.defects(tuple(None if j in X else u for j, u in enumerate(word))))

    def test_nine_minimal_example(self):
        w = b.nine()
        active = tuple(r["index"] for r in w if r["in_nine"])
        self.assertEqual(len(active), 9)
        cuts = list(a.cuts(4))
        for vtx in active:
            surviving = set(active)-{vtx}
            size = len(surviving)
            while surviving:
                for separator in cuts:
                    cut = {j for j in surviving if (separator >> j) & 1}
                    if cut:
                        owner = w[min(cut)]["target"]
                        if cut == {j for j in surviving if w[j]["target"] == owner}:
                            surviving -= cut
                            break
                self.assertLess(len(surviving), size)
                size = len(surviving)

    def test_witness_corruption(self):
        row = dict(points="01234567", labels="01123023", classes=3,
                   mass=2, a="1.-1.-1.1.0.0.0.0", b="0.1.1.-1.-1.0.0.0")
        with self.assertRaises(AssertionError):
            v.witness(row)
        with self.assertRaises(AssertionError):
            v.realizable(dict(labels="00010000", hit=0, order="01", cuts="255.255"),
                          {255:(1, 0, 0, 0)})


if __name__ == "__main__":
    unittest.main()
