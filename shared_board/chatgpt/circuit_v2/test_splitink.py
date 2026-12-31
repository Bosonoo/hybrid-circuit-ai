"""Public, standard-library tests of SPLITINK panels and decisions."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import splitink_count as a
from splitink_count import c


class Design(unittest.TestCase):
    def test_legacy_alignment(self):
        for i in c.SEEDS:
            jobs = c.w.pairs(i)
            for epoch in (0, 2):
                for arm in c.ARMS:
                    self.assertEqual(c.batch(c.w.TRAIN, arm, epoch, jobs[:16]),
                                     c.w.batch(arm, epoch, jobs[:16]))

    def test_panels(self):
        for k in c.f.TABLES:
            train, held = c.deck(k)
            self.assertEqual(len({x[:2] for x in train+held}), 414)
            primary, extra = c.exams(k).values()
            self.assertTrue(set(primary).isdisjoint(extra))
            allowed = [(i, j) for i, (a1, b, m) in enumerate(held)
                       for j, (u, t, y) in enumerate(held)
                       if m == u and b != t and len({a1, m, y}) == 3]
            self.assertTrue(set(allowed) >= set(primary+extra))
            self.assertEqual(len(allowed), c.TRIP_COUNTS[k][1])
            for i in c.SEEDS:
                pairs = c.draw(k, i)
                self.assertEqual(len({frozenset(x) for x in pairs}), 2048)
                for idx in range(0, len(pairs), 16):
                    jobs = pairs[idx:idx+16]
                    c.check(*(c.batch(train, arm, 5, jobs) for arm in c.ARMS))
            ids = list(c.schedule(k, 1, "vary"))
            self.assertEqual(len(ids), 4096)

    def test_bad_match(self):
        x = c.batch(c.w.TRAIN, "agree", 1, c.w.pairs(1)[:16])
        with self.assertRaises(AssertionError):
            c.check(x, x)


class Outcomes(unittest.TestCase):
    def test_both_directions(self):
        cards = ((1, 2, 4, 3, 5), (1, 5, 9, 3, 7))
        answers = [(5, 5, 7), (7, 7, 5)]
        swapped = [(7, 5, 7), (5, 7, 5)]
        data = [(v[2], v[2], [answers[j]]+[swapped[j]]*9, ())
                for j, v in enumerate(cards)]
        o, tests, _ = a.criteria(cards, data)
        self.assertEqual(o["complete"], [True])
        self.assertEqual(tests[0]["joint"], [False])
        self.assertEqual(tests[1]["joint"], [True])
        data[1][2][1] = (5, 7, -1)
        _, tests, _ = a.criteria(cards, data)
        self.assertEqual(tests[1]["joint"], [False])
        self.assertEqual(tests[1]["take"], [True])
        data[1] = (-1, 9, data[1][2], ())
        o, tests, _ = a.criteria(cards, data)
        self.assertEqual(o["complete"], [False])
        self.assertEqual(tests[2]["take"], [False])

    def test_interaction_and_continuity(self):
        j = [0, 10, 0, 0, 30, 60, 0, 93]
        self.assertEqual(a.rule(100, 93, j)["passes"], 0)
        j[7] = 90
        self.assertEqual(a.rule(100, 90, j)["passes"], 1)
        j[1] = 11
        self.assertEqual(a.rule(100, 90, j)["passes"], 0)
        s = [1]*20
        self.assertEqual(a.additive(s, [0]+s[1:], 114)["passes"], 1)
        self.assertEqual(a.additive(s, [0]+s[1:], 113)["passes"], 0)
        self.assertEqual(a.additive(s, [0, 0]+s[2:], 120)["passes"], 0)
        self.assertEqual(a.identical([(1, -1, -1), (0, 0, 0)], [(1, -1, -1), (0, 1, 0)]), 3)

    def test_alphabet(self):
        values = list(range(-1, 23))+list(range(6))
        code = a.encode(values)
        self.assertEqual([t for row in a.decode(code) for t in row], values)
        for bad in (code[:-1], "z"+code[1:]):
            with self.assertRaises(AssertionError):
                a.decode(bad)


if __name__ == "__main__":
    unittest.main()
