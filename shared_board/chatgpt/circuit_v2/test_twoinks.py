"""Synthetic controls. No trained writer, measurement, sweep or checkpoint required."""
import sys
from pathlib import Path
from collections import defaultdict
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import twoinks_count as t
from twoinks_count import a, c


def toy(primed):
    gold, data = [], []
    panel = c.exams()["next"]
    for j, (_, b) in enumerate(panel):
        middle, service, dest = c.HELD[b]
        alt = c.HELD[panel[j ^ 1][1]][2]
        row = dict(sent=middle, first=middle, refer_own=dest, name_own=dest,
                   redirect_own=alt, refer_swap=dest, name_swap=dest, redirect_swap=alt)
        choices = []
        for mask in range(8):
            for q in range(3):
                for d in c.RANGE:
                    changed = mask & primed == primed
                    if q == 0:
                        chosen = c.TABLE[d, service] if changed else dest
                    else:
                        chosen = (dest, alt)[q-1]
                    choices.append(a.code(chosen))
        gold.append(row)
        data.append("".join(choices))
    return gold, data


class Tests(unittest.TestCase):
    def test_synthetic_switch(self):
        for primed in (1, 2, 3, 5, 6, 7):
            rows, paths = toy(primed)
            entries, reverse = defaultdict(list), defaultdict(list)
            study = "null" if primed == 1 else "vary"
            t.score((2, study, "next"), rows, paths, entries, False)
            t.score((2, study, "next"), rows, paths, reverse, True)
            for name in entries:
                by = lambda values: sorted(values, key=lambda v: str(list(v.values())))
                self.assertEqual(by(entries[name]), by(reverse[name]))
            rec, = entries["summary"]
            self.assertEqual((rec["ordinary"], rec["late"], rec["coherent"]), (39, 0, 39))
            self.assertEqual(rec["write_recovery"], int(not primed & 1))
            for row in entries["pairs"]:
                self.assertEqual(row["after"], 39*int(row["mask"] & primed == primed))
            field, = [v for v in entries["decomposition"] if v["question"] == "joint"]
            self.assertEqual(field["interaction"+str(primed)], 39)

    def test_against_tampering(self):
        gold, data = toy(2)
        b = t.decode(data[0])
        with self.assertRaises(AssertionError):
            t.audit(gold[0], gold[1], b, True)
        b[4][2][gold[1]["sent"]] = -1
        with self.assertRaises(AssertionError):
            t.audit(gold[0], gold[1], b, False)
        with self.assertRaises(AssertionError):
            t.decode(data[0][:-1])

    def test_recovery(self):
        self.assertEqual(t.criterion(24, 2, 13)["recovered"], 1)
        self.assertEqual(t.criterion(25, 2, 13)["recovered"], 0)
        self.assertEqual(t.criterion(24, 24, 24)["recovered"], 0)
        self.assertEqual(t.criterion(22, 11, 3)["gain"], -8)
        with self.assertRaises(AssertionError):
            t.criterion(23, 4, 24)

    def test_decomposition(self):
        for v in range(256):
            f = {k: (v >> k) & 1 for k in t.ALL}
            r = t.game(f)
            self.assertEqual(sum(r[f"share6_{bit}"] for bit in t.BITS), 6*(f[7]-f[0]))
        self.assertEqual(t.game({k: int(k == 7) for k in t.ALL})["share6_4"], 2)
        self.assertEqual(t.game({k: int(not (k & 1)) for k in t.ALL})["share6_1"], -6)

    def test_table(self):
        with TemporaryDirectory() as d, patch.object(t.r, "ROOT", Path(d)):
            v = [dict(a=str(j)) for j in range(9)]
            t.table("runs", v, 3, True)
            t.table("runs", v, 3, False)
            self.assertEqual(v, t.r.rows("runs", t.FAMILY))
            with self.assertRaises(AssertionError):
                t.table("runs", v[::-1], 3, True)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
