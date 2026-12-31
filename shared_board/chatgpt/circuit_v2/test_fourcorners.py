"""Tests independent of the neural software for the FOURCORNERS design."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourcorners_cases as c
import fourcorners_train as run
from exception_sources import Audit


class Design(unittest.TestCase):
    def test_margins(self):
        # Two alternating diagonals are indistinguishable in all three
        # projections. Enumerate the fiber rather than assuming it.
        cases = []
        for ys in product((0, 1), repeat=4):
            rows = list(zip((0, 0, 1, 1), (0, 1, 0, 1), ys))
            if all(set(z.values()) == {1} and len(z) == 4 for z in c.margins(rows)):
                cases.append(ys)
        self.assertEqual(cases, [(0, 1, 1, 0), (1, 0, 0, 1)])

    def test_decks(self):
        run.freeze()
        self.assertEqual(c.SKIPS, ())
        self.assertEqual(c.TABLES, (3053555259, 3341860640, 3703687255))
        self.assertEqual(c.STARTS, (2041420963, 407172583, 3997260130))
        self.assertTrue(set(c.order()).isdisjoint(c.parent.order()))
        self.assertEqual(len(set(c.order())), 36)
        for t in c.TABLES:
            clean = c.full(t)
            u, v, p, q = [c.decks(t, a, True) for a in c.ARMS]
            self.assertEqual((u, v), (p, q))
            self.assertEqual(u[1:], v[1:])
            self.assertEqual(u[1:], [clean[300:415], clean[415:]])
            for i in range(3):
                def reduced(lst):
                    return sorted(row[:i] + row[i+1:] for row in lst)
                self.assertEqual(reduced(u[0]), reduced(v[0]))
            changed = {i for i in range(300) if u[0][i] != v[0][i]}
            self.assertEqual(len(changed), 24)
            for j in range(300):
                self.assertEqual(len({clean[j], u[0][j], v[0][j]}), 3 if j in changed else 1)
            for dim in range(3):
                self.assertEqual(sorted(Counter(u[0][j][dim] for j in changed).values()), [2]*12)
            for member, peer in ((u, v), (v, u)):
                for i1, i2, i3, i4 in c.assignment(t)[3]:
                    a, b, d, e = (member[0][j] for j in (i1, i2, i3, i4))
                    self.assertEqual((a[0], d[0], a[1], b[1]), (b[0], e[0], d[1], e[1]))
                    self.assertNotEqual(a[-1], b[-1])
                    self.assertEqual((a[-1], b[-1]), (e[-1], d[-1]))
                    self.assertEqual((peer[0][i1][-1], peer[0][i2][-1]), (b[-1], a[-1]))

    def test_draws(self):
        for i, t in enumerate(c.TABLES):
            def seed(kind):
                return int.from_bytes(sha256((c.KEY+"/"+kind+"/"+str(i)).encode()).digest()[:4], "big")
            self.assertEqual(seed("table"), t)
            self.assertEqual(seed("start"), c.STARTS[i])
            deck = c.full(t)
            around = {i: set() for i in range(23)}
            for r, col, _ in deck[:300]:
                around[r].add(col)
            ranked = []
            for r in around:
                for s in range(r+1, 23):
                    for u, v in combinations(sorted(around[r] & around[s]), 2):
                        ranked.append((r, s, u, v))
            random.Random(seed("block")).shuffle(ranked)
            used = []
            for _ in range(6):
                chosen = ranked[0]
                used.append(chosen)
                ranked = [b for b in ranked if set(b[:2]).isdisjoint(chosen[:2]) and
                          set(b[2:]).isdisjoint(chosen[2:])]
            pairs = {(a,b):z for a,b,z in deck}
            letters = list(range(23))
            gen = random.Random(seed("label"))
            for item, (r, s, u, v) in zip(c.BLOCKS[t], used, strict=True):
                forbidden = [pairs[x,y] for x in [r,s] for y in [u,v]]
                a, b = gen.sample([z for z in letters if z not in forbidden], 2)
                letters.remove(a)
                letters.remove(b)
                self.assertEqual(item, (r,s,u,v,a,b))
            self.assertTrue(c.covers(deck[300:415]))
            graph = Audit(23, [z[:2] for z in deck[300:415]])
            self.assertIsNotNone(graph.complete(frozenset()))

    def test_masks(self):
        masks = c.principal_masks()
        self.assertEqual(len(masks), 11)
        self.assertEqual(c.parent.principal_masks(), dict(list(masks.items())[:9]))
        pool = set(masks.values()) | {c.reverse_mask(a) for a in masks.values()}
        self.assertEqual(len(pool), 22)
        for row in pool:
            self.assertEqual(sorted(row), list("a"*64 + "b"*64))
        for blocks in combinations(range(4), 2):
            self.assertIn("".join("a"*32 if j in blocks else "b"*32 for j in range(4)), pool)


if __name__ == "__main__":
    unittest.main()
