"""Synthetic terminal readings. The public solver itself needs no PyTorch."""
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorehull_extract as ex
import scorehull as h
from test_scorehull import B, unit


class Inputs(unittest.TestCase):
    def test_shared_scale(self):
        values = [[.25, 0, .8], [1.125, -.2, 1.5]]
        a, b = ex.dyadic(values)
        scale = 4*a[0]
        self.assertEqual([F(v, scale) for v in a+b], list(map(F, sum(values, []))))

    def test_face(self):
        def pad(x):
            return x+[0]*28
        hidden = [pad(r) for r in unit(4)]
        roles = [pad([-z for z in r]) for r in B]*5+[pad([-z for z in r]) for r in B[:2]]
        target = pad([0]*4)
        for j in (0, 10, 22):
            e = roles[:j]+[target]+roles[j:]
            row = ex.matrix(dict(goal=j), (0, 1, 2, 3), hidden, e)
            x = [[row[f"x{a}_{i}"] for i in h.I4] for a in h.I4]
            self.assertEqual(x, B)
            self.assertEqual(h.bound(h.gram(row, "g"), h.gram(row, "b"), x), 1)

    def test_no_face(self):
        row = ex.matrix(dict(goal=0), (), [[.75]*32]*4, [[.625]*32]*23)
        self.assertEqual(h.gram(row, "b"), [[0]*4]*4)
        self.assertTrue(all(v == 0 for f, v in row.items() if f.startswith("x")))
        self.assertIsNone(h.gap(h.gram(row, "g")))


if __name__ == "__main__":
    unittest.main()
