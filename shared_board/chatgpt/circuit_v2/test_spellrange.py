"""SPELLRANGE. Compare the reductions with literal finite power sets."""
from pathlib import Path
from itertools import product, combinations
from random import Random
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import spellrange as sr
from coattain import solve


def literal(b, d, atoms):
    # No thresholding, support selection, or atom reduction here.
    prices = {}
    def value(v):
        if v not in prices:
            prices[v] = solve(b, d, v)[0]
        return 1/(1+prices[v])
    best = [0, 1]
    for count in range(1, len(atoms)+1):
        for subset in combinations(atoms, count):
            h = sr.envelope(subset)
            if max(h) != 1:
                continue
            f = value(h)
            a = min(value(row) for row in subset)
            assert 0 < f <= a < 1
            best = [max(best[0], a-f), max(best[1], a/f)]
    return tuple(best)


class Exact(unittest.TestCase):
    def compare(self, b, atoms, truth):
        res, full, count, n = sr.strongest(atoms, sr.Session(b, 32))
        self.assertEqual((res["difference"][0], res["quotient"][0]), truth)
        self.assertTrue(1 <= count <= n)
        self.assertLessEqual(full[0], full[1])
        for score, f, a, ids, size in res.values():
            self.assertTrue(1 <= len(ids) <= min(size, len(b[0])))
            self.assertTrue(0 < f <= a < 1)

    def test_literal(self):
        rng = Random(913)
        words = [w for n in (1, 2) for w in product(range(2), repeat=n)]
        for letters in words:
            target = (*letters, 2)
            all_words = tuple(sr.harm(target, w, 3) for w in words)
            sparse = sr.minimal(target, 3, 2)
            for size in (1, 2, 3, 4):
                for _ in range(3):
                    b = tuple((rng.randrange(1, 7),
                               *(rng.randrange(-6, 7) for _ in range(size-1)))
                              for __ in all_words[0])
                    answer = literal(b, 32, all_words)
                    self.compare(b, all_words, answer)
                    self.compare(b, sparse, answer)
                    self.compare(b, (*sparse[::-1], *sparse), answer)

    def test_dominance(self):
        words = [w for n in (1, 2, 3, 4) for w in product(range(3), repeat=n)]
        for key in words:
            target = (*key, 3)
            single = sr.minimal(target, 4, 4)
            for word in words:
                if word == key:
                    continue
                h = sr.harm(target, word, 4)
                smaller = [x for x in single if all(a <= b for a, b in zip(x, h))]
                self.assertTrue(smaller)
                self.assertEqual(sr.envelope(smaller), h)

    def test_two_binary_slots(self):
        # In this signed example the familiar AB/BA ratio is unbounded as eps -> 0.
        atoms = [(-1, 1), (1, -1), (1, 1), (-1, -1)]
        b = ((16, -12), (-12, 16))
        self.compare(b, atoms, literal(b, 32, atoms))
        res, whole, _, _ = sr.strongest(atoms, sr.Session(b, 32))
        self.assertEqual(res["difference"][0], sr.F(1, 3)-sr.F(1, 17))
        self.assertEqual(res["quotient"][0], sr.F(17, 3))
        self.assertEqual(whole, (sr.F(1, 17), sr.F(1, 17)))

    def test_ties(self):
        atoms = [(1, 0, -1), (0, 1, -1), (-1, 0, 1), (-1, -1, -1)]
        b = ((16, 16),)*3
        self.compare(b, atoms, (0, 1))

    def test_cache(self):
        b = ((2, -1), (-1, 2), (2, -1), (2, -1))
        s = sr.Session(b, 32)
        for h in product((-1, 0, 1), repeat=4):
            self.assertEqual(s.price(h)[0], solve(b, 32, h)[0])
        self.assertTrue(len(s.cache) < s.calls)

    def test_mass(self):
        self.assertEqual(sr.mass_test([.25, .25, .5]*7, 3), (0, 0))
        self.assertEqual(sr.mass_test([.25, .25, .5+2**-23]*7, 3), (7, 120))


if __name__ == "__main__":
    unittest.main()
