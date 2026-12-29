"""Artificial decisions only. These are tests of the rules, never outcome data."""
from copy import deepcopy
import unittest

import crossfoot_score as score


def examples():
    arms = {}
    for a in score.CONDITIONS:
        rows, pairs = [], []
        for panel in ("familiar", "recast"):
            for i in range(48):
                s = int(a == "joint" and i < (6 if panel == "recast" else 4))
                item = dict(panel=panel, j=i//4, first=i//2%2, voice=i%2, silent=1, roles=1,
                            operands=1, counts=s, complete=s)
                pairs.append(item)
                rows.extend(dict(item, rev=d, raw=0, bad=0, live=63) for d in (0, 1))
        arms[a] = rows, pairs
    return arms


class Scoring(unittest.TestCase):
    def test_pass_does_not_promote(self):
        out = score.development(1, examples())
        self.assertTrue(out["joint_development"])
        self.assertFalse(out["promoted"])
        self.assertEqual(len(out["comparisons"]), 12)

    def test_every_control_needed(self):
        for other in score.CONTROLS:
            data = examples()
            data[other] = deepcopy(data["joint"])
            self.assertFalse(score.development(1, data)["joint_development"])

    def test_protection(self):
        for k, value in (("raw", 1), ("bad", 1), ("live", 62), ("silent", 0)):
            data = examples()
            data["joint"][0][0][k] = value
            self.assertFalse(score.development(1, data)["joint_development"])
        for k in ("roles", "operands", "counts"):
            data = examples()
            data["joint"][1][-48][k] = 0
            self.assertFalse(score.development(1, data)["joint_development"])

    def test_inadequate_or_unpaired_data(self):
        data = examples()
        data["joint"][0].reverse()
        with self.assertRaises(AssertionError):
            score.development(1, data)
        data = examples()
        del data["local"]
        with self.assertRaises(AssertionError):
            score.development(1, data)


if __name__ == "__main__":
    unittest.main()
