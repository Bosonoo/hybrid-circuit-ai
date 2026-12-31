"""Checks on generated scores without calling a trained model."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecone_count as c
import scorecone_extract as ex
from scorecone_math import pair
import torch


class Normals(unittest.TestCase):
    def test_dyadic(self):
        rows = [[0.1, -0.1], [1.5, -0.01], [-0.02, 0.2]]
        a = ex.difference(rows, 0, 1)
        actual = [Fraction(x)-Fraction(y) for x, y in rows]
        for j in range(3):
            self.assertEqual(a[0]*actual[j], a[j]*actual[0])
        self.assertLess(a[-1], 0)
        self.assertEqual(ex.difference([[0.0, -0.0]]*3, 0, 1), (0, 0, 0))

    def test_mask_card_and_reversal(self):
        cards = [(0, 12, 3, 11, 13), (0, 9, 10, 11, 15)]
        z = torch.arange(10*3*2*23, dtype=torch.float64).view(10, 3, 2, 23)
        z[4].neg_()
        tag = dict(table=1)
        v = ex.normals(z, cards, tag, False)
        self.assertEqual(v, ex.normals(z.flip(2), cards, tag, True))
        self.assertEqual([x["target"] for x in v], [15,13,15,13,15,13])
        for row in v:
            for j in range(22):
                factor = 1 if j < row["target"] else -1
                self.assertEqual([row[k] for k in c.FIELDS[3*j:3*j+3]],
                                 [factor, factor, -factor])

    def test_certificates(self):
        for group in [[(2, 3, -1)]*22, [(0, 1, -2), (0, -1, 2)]*11]:
            for reverse in (True, False):
                ok, proof = c.signed(group, reverse)
                row = c.certify(ok, proof)
                self.assertEqual(c.unpack({k:str(v)for k,v in row.items()}), (ok,proof))
                if not ok:
                    with self.assertRaises(AssertionError):
                        c.m.verify_separator(group, False, proof[1:])

    def test_whole_case(self):
        k, i, a, p = key = (193051, 1, "vary", "onward")
        cards = c.c.questions(k, p)
        n = len(cards)//2
        # All six desired decisions feasible, requiring unequal gains.
        data, inputs = {}, {}
        for j, (x, s, m, t, y) in enumerate(cards):
            v = cards[j ^ 1][-1]
            no, yes = (y, y, v), (v, y, v)
            answers = [no]*10
            answers[1] = answers[5] = yes
            data[j] = m, m, answers, None
            inputs[j, 0] = [(-1, 1, -4)]*22
            inputs[j, 1] = inputs[j, 2] = [(1, 1, 1)]*22
        dest = defaultdict(list)
        c.evaluate(key, inputs, data, dest, {}, False, False)
        self.assertEqual(len(dest["best"]), 9)
        for row in dest["best"]:
            self.assertEqual(row["n"], n)
            self.assertEqual(row["A"], 0)
            self.assertEqual(row["best"], n if row["mode"] != "equal" else 0)
        self.assertEqual(len(dest["proof"]), n*8)


if __name__ == "__main__":
    unittest.main()
