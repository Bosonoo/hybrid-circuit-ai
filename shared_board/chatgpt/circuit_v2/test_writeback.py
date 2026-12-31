"""WRITEBACK preflight. Synthetic components, never a trained two-leg endpoint."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import writeback_cases as c
import writeback_public as pub


def perfect(part):
    result = []
    rows = c.exams()[part]
    for j, (_, b) in enumerate(rows):
        y, s, v = c.HELD[b]
        z = c.HELD[rows[j ^ 1][1]][2]
        r = dict(sent=y, first=y, refer_own=v, name_own=v, redirect_own=z,
                 refer_swap=z, name_swap=v, redirect_swap=z)
        if part == "onward":
            seq = [c.TABLE[d, s] for d in c.RANGE]
            r.update(recall=seq.copy(), visible=seq.copy(), interfere=[v]*23)
        result.append(r)
    return result


class Deck(unittest.TestCase):
    def test_course(self):
        for i in c.SEEDS:
            self.assertEqual(len(c.pairs(i)), 2048)
            for n, (e, jobs) in enumerate(c.grid(i)):
                self.assertEqual(e, n//128)
                if n % 128 == 0:
                    seen = []
                seen.extend(jobs)
                c.check(c.batch("agree", e, jobs), c.batch("vary", e, jobs))
                if n % 128 == 127:
                    self.assertCountEqual(seen, c.pairs(i))
            self.assertEqual(n, 4095)

    def test_panels(self):
        for which, n in (("onward", 270), ("next", 78)):
            items = c.exams()[which]
            self.assertEqual(len(items), n)
            self.assertTrue(all(c.HELD[a][2] == c.HELD[b][0] for a, b in items))

    def test_codes(self):
        for j in range(-1, 23):
            self.assertEqual([j], pub.parse(pub.code(j), 1))
        with self.assertRaises(AssertionError):
            pub.parse("y", 1)


class Scoring(unittest.TestCase):
    def test_full(self):
        data = {(i, a, p): perfect(p) for i in c.SEEDS for a in pub.MODES for p in c.PANELS}
        f = pub.score(data)
        self.assertEqual(f, pub.score(data, True))
        self.assertTrue(all(pub.render(r) for r in f.values()))
        for d in f["main"]:
            self.assertEqual([d[k] for k in ("primary", "controlled", "switch")], [0, 1, 135])
        for d in f["bounds"]:
            self.assertEqual([d[k] for k in ("direct", "shared", "service", "local", "fixed", "visible")],
                             [6210]*6)
            self.assertEqual(d["all_fixed"], 270)

    def test_pair(self):
        r = perfect("next")
        r[17]["refer_swap"] = r[17]["refer_own"]
        hist, pair = pub.flags("next", r)
        self.assertEqual(sum(x["joint"] for x in pair), 38)
        self.assertEqual(sum(x["all"] for x in pair), 39)
        r[16]["first"] = -1
        self.assertFalse(pub.flags("next", r)[1][8]["access"])
        self.assertTrue(hist[16]["access"])

    def test_intersection(self):
        p = pub.flags("onward", perfect("onward"))[1]
        a, v = copy.deepcopy(p), copy.deepcopy(p)
        for d in a[:30]:
            d["all"] = False
        self.assertEqual(pub.decisions(dict(agree=a, vary=v), 135)["primary"], 1)
        for d in v[8:15]:
            d["named"] = False
        self.assertEqual(pub.decisions(dict(agree=a, vary=v), 135)["primary"], 0)

    def test_mismatch(self):
        r = perfect("onward")
        r[0]["refer_swap"] = -1
        with self.assertRaises(AssertionError):
            pub.flags("onward", r)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
