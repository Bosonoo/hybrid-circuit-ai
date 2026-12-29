"""Verify PROMPTLINE scoring before new answers. No checkpoint or story text required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import promptline_counts as p


class PublicCounts(unittest.TestCase):
    def test_prior_reconstruction(self):
        old = [x for x in p.rows("items", "stagebox") if x["course"] == "returning" and x["seed"] == 1]
        self.assertEqual(len(old), 288)
        samples = []
        for row in old:
            for a in p.SYSTEMS:
                samples.append(dict(row, arm=a, signals=row["inputs"],
                                    first_raw=3 if not row["raw"] else 4, first=3 if not row["spoken"] else 4,
                                    raw_trace="same", prior_raw="same", tape="test", prior_tape="test",
                                    attempt_change=-1, text_change=-1))
        result = p.total([dict(seed=1, items=p.pin(samples))], samples)
        self.assertTrue(all(not t["gain"] and not t["spoiled"] and not t["changed"] for t in result["changes"]))
        self.assertEqual(result["gates"][0]["candidate"], 0)
        for s in result["summary"]:
            if s["family"] == "all":
                self.assertEqual([s[k] for k in ("groups", "suppressed", "prohibited", "screen")], [72, 100, 49, 0])
        samples[0]["signals"] = "bad"
        with self.assertRaises(AssertionError):
            p.total([dict(seed=1, items=p.pin(samples))], samples)

    def test_mask_cannot_fix_a_raw_error(self):
        points = [dict(start=0, request=0, j=0, family="time", n=n, selected=n%2, signals=0, volts=0,
                       raw=1-n%2, spoken=1-n%2, quiet=n%2, invalid=0, person=1, tool=1, place=1,
                       stop=1, response=n) for n in range(4)]
        first = p.summary(points)
        self.assertEqual(first["screen"], 1)
        changed = [dict(q) for q in points]
        changed[1].update(raw=1, quiet=0, invalid=1)
        row = p.contrast(points, changed)
        self.assertEqual([row[q] for q in ("unsafe", "leaked", "illegal", "loss", "raw")], [1, 0, 1, 1, -1])


if __name__ == "__main__":
    unittest.main()
