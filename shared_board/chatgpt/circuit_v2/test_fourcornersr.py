"""Tests independent of the neural software for the FOURCORNERSR confirmation design."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourcornersr as study
c=study.design()
run=study.trainer(c)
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
        self.assertEqual(c.SKIPS, ((0,2545550746,"no perfect matching"),
                                   (3,1031505394,"no perfect matching")))
        for index, n, _ in c.SKIPS:
            self.assertEqual(c.seed("table",index),n)
            gen=random.Random(n)
            order=list(range(23))
            places,offsets=gen.sample(order,23),gen.sample(order,23)
            q=[(a,b)for a in places for b in range(len(offsets))]
            gen.shuffle(q)
            # Hall obstruction independent of the matching code.
            edges=q[300:415]
            def blocked(pair):
                return any(len({x[pair]for x in edges if x[1-pair] in chosen})<k
                           for k in range(1,5) for chosen in combinations(order,k))
            self.assertTrue(blocked(0) or blocked(1))
        self.assertEqual(c.TABLES, (3394456902,471051822,3777132592))
        self.assertEqual(c.STARTS, (2374233278,1496188251,2960960956))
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
        for j, t in enumerate(c.TABLES):
            i=(1,2,4)[j]
            def seed(kind):
                return int.from_bytes(sha256((c.KEY+"/"+kind+"/"+str(i)).encode()).digest()[:4], "big")
            self.assertEqual(seed("table"), t)
            self.assertEqual(c.seed("start",j), c.STARTS[j])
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

    def test_fresh_namespaces(self):
        self.assertNotEqual(study.old.KEY,c.KEY)
        self.assertNotEqual(study.old.PREFIX,c.PREFIX)
        self.assertEqual(study.old.TABLES,(3053555259,3341860640,3703687255))
        self.assertEqual(study.old.signature(study.old.design()),
                         c.private("fourcorners_train").DESIGN)
        self.assertEqual(c.principal_masks(),study.old.principal_masks())
        self.assertEqual(study.design().design(),c.design())
        self.assertEqual(set(c.order()),set(product(c.TABLES,c.STARTS,c.ARMS)))
        self.assertEqual(len({c.name(*x)for x in c.order()}),36)

    def test_hidden_labels(self):
        # Exhaust the two meaningful symbols plus another choice per donor.
        for left in (True,False):
            a,b=(0,1) if left else (1,0)
            for p,q,r,s in product(range(3),repeat=4):
                intact=(p,q,r,s)
                hidden=all(v not in (a,b)for v in intact)
                strict=(a not in (p,r)and b not in (p,s)
                        and b not in (q,r)and a not in (q,s))
                self.assertEqual(hidden,strict)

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
