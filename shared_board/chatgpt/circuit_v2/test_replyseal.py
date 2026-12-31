"""REPLYSEAL. Finite checks using no observed behavior."""
from collections import defaultdict
from fractions import Fraction as Q
import itertools
from pathlib import Path
import random
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replyseal_width as graph
import replyseal as r


def cases():
    # Recreate the test pairing only. All results below are scripted.
    trips = defaultdict(list)
    for u, (x, a, m) in enumerate(r.RESERVE):
        for v, (y, b, z) in enumerate(r.RESERVE):
            if m == y and a != b and len({x, y, z}) == 3:
                trips[x, b].append((u, v))
    return [pair for k in sorted(trips) for pair in trips[k][:len(trips[k])//2*2]]


def fake(mode):
    history, tape = [], []
    for j, (a, b) in enumerate(cases()):
        i, s, y = r.RESERVE[b]
        history.append(dict(j=str(j), record=str(j), state=str(a), first_i=a, next_i=b,
                            middle=i, end=y, first=i, first_raw=str(i)))
        delta = dict(perfect=0, rotate=1, early=a % 23, late=s, zeros=0, wrong=0)[mode]
        output = [r.ROUTE[(d + delta) % 23, s] for d in r.IDX]
        if mode == "zeros":
            output = [r.ROUTE[0, s]] * 23
        if mode == "wrong":
            output = [-1 - d % 3 for d in r.IDX]
        tape.append(dict(j=str(j), source=str(j),
                         complete="".join(r.SYMBOLS[k+3] for k in output)))
    return history, tape


class Graphs(unittest.TestCase):
    def test_boolean(self):
        for n in (1, 2, 3):
            for bits in itertools.product((False, True), repeat=n*n):
                a = [bits[j:j+n] for j in range(0, n*n, n)]
                best = max(sum(a[i][d] for i, d in enumerate(p))
                           for p in itertools.permutations(range(n)))
                self.assertEqual(graph.width(a)[0], best)

    def test_fractions(self):
        rng = random.Random(302210)
        for n in range(2, 8):
            for j in range(5):
                a = [[Q(rng.randint(0, 9), 9) for d in range(n)] for i in range(n)]
                out = list(graph.profile(a))
                levels = {x for row in a for x in row}.union(graph.LEVELS)
                self.assertEqual(len(levels), len(out))
                by_size = [Q(0)] * n
                for p in itertools.permutations(range(n)):
                    values = sorted((a[i][d] for i, d in enumerate(p)), reverse=True)
                    by_size = list(map(max, by_size, values))
                got = [max(q for q, _, cert in out if cert[0] > k) for k in range(n)]
                self.assertEqual(got, by_size)

    def test_uncovered(self):
        a = [[True, True], [False, False]]
        answer = graph.width(a)
        size, p = answer[:2]
        self.assertEqual(size, 1)
        with self.assertRaises(AssertionError):
            graph.verify(a, (size, p, [0, 0], [1, 0]))
        with self.assertRaises(AssertionError):
            graph.verify(a, (size, [0, 0], [1, 0], [0, 0]))
        with self.assertRaises(AssertionError):
            graph.verify(a, (size, p, [0, 0], [0, 0]))

    def test_fraction_required(self):
        with self.assertRaises(AssertionError):
            graph.levels([[0.5]])

    def test_adjacent_levels(self):
        a = [[Q(4, 5), Q(0)], [Q(0), Q(4, 5) - Q(1, 10**30)]]
        heights = {q: cert[0] for q, _, cert in graph.profile(a)}
        self.assertEqual(heights[Q(4, 5)], 1)
        self.assertEqual(heights[a[1][1]], 2)


class Symbols(unittest.TestCase):
    def test_fixed_and_swapped(self):
        for name in ("perfect", "rotate", "wrong"):
            valid = name != "wrong"
            direct = name == "perfect"
            reference = dict(direct=6210*direct, common=6210*valid, service=6210*valid,
                             local=6210*valid, target=270*direct, oracle=270*valid)
            out = defaultdict(list)
            r.analyze({"channel": name}, *fake(name), reference, out)
            self.assertEqual(len(out["assignments"]), 100)
            for row, size in zip(out["summary"], (100, 74), strict=True):
                self.assertEqual(row["good"], size*direct)
                self.assertEqual(row["possible"], size*valid)
                self.assertEqual(row["perfect"], size*valid)
            for row in out["width"]:
                if row["num"]:
                    self.assertEqual(row["maximum"], 23*valid)
                    self.assertEqual(row["direct"], 23*direct)

    def test_no_channel(self):
        history, tape = fake("zeros")
        target = sum(row["middle"] == 0 for row in history)
        reference = dict(direct=270, common=270, service=270,
                         local=270, target=target, oracle=target)
        out = defaultdict(list)
        r.analyze({}, history, tape, reference, out)
        self.assertTrue(all(row["maximum"] == (1 if row["num"] else 23) for row in out["width"]))

    def test_timing_matters(self):
        for name in ("early", "late"):
            legs, svc = r.histories(*fake(name))
            ahead = sum(r.assignment(r.matrix(records))[0] for records in legs.values())
            informed = sum(r.assignment(r.matrix(records))[0] for records in svc.values())
            if name == "early":
                self.assertEqual(ahead, 6210)
                self.assertLess(informed, ahead)
            else:
                self.assertEqual(informed, 6210)
                self.assertLess(ahead, informed)

    def test_corrupt_state(self):
        h, tape = fake("perfect")
        n = next(i for i, q in enumerate(h) if sum(x["first_i"] == q["first_i"] for x in h) > 1)
        h[n]["state"] = "other"
        with self.assertRaises(AssertionError):
            r.histories(h, tape)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            r.export("example", [{"n": 1}], True, directory=p)
            with self.assertRaises(AssertionError):
                r.export("example", [{"n": 2}], True, directory=p)
            r.export("example", [{"n": 1}], False, directory=p)


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
