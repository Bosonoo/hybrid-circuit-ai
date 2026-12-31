"""Design checks for RULEPATCHR. No training, weights or outcomes."""
from pathlib import Path
import hashlib
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factortable_cases as parent
import rulepatch_cases as first
import rulepatchr_cases as task
import rulepatchr_train as runner
from exception_sources import Audit


class Replication(unittest.TestCase):
    def test_draws_and_state_isolation(self):
        runner.freeze()
        self.assertEqual(task.SKIPS, ())
        self.assertEqual(task.TABLES, (3768262094, 2294641753, 3658201976))
        self.assertEqual(task.STARTS, (64775104, 4132075078, 451814485))
        for k, seq in (("table", task.TABLES), ("start", task.STARTS)):
            for j, expected in enumerate(seq):
                b = (task.KEY + "/" + k + "/" + str(j)).encode()
                self.assertEqual(int.from_bytes(hashlib.sha256(b).digest()[:4], "big"), expected)
        self.assertEqual(first.TABLES, parent.TABLES)
        self.assertEqual(first.STARTS, parent.STARTS)
        self.assertEqual(first.TABLES, (193051, 507667, 820993))
        self.assertTrue(set(task.order()).isdisjoint(first.order()))
        self.assertEqual(len(set(task.order())), 36)
        with self.assertRaises(ValueError):
            task.full(first.TABLES[0])

    def test_new_tables(self):
        for t, attempt in zip(task.TABLES, (68, 20, 21), strict=True):
            g = random.Random(t)
            a = g.sample(range(23), 23)
            b = g.sample(range(23), 23)
            raw = [(x, j, a[(a.index(x) + k) % 23]) for x in a for j, k in enumerate(b)]
            g.shuffle(raw)
            self.assertEqual(task.full(t), raw)
            graph = Audit(23, [v[:2] for v in raw[300:415]], True)
            matching = graph.complete(frozenset())
            for axis in (0, 1):
                self.assertEqual({graph.edges[e][axis] for e in matching}, set(range(23)))
            idx, l, r, tries = task.assignment(t)
            self.assertEqual(tries, attempt)
            self.assertEqual(len(set(idx)), 23)
            for i in range(3):
                self.assertEqual({raw[j][i] for j in idx}, set(range(23)))
            self.assertTrue(all(len({raw[j][2], x, y}) == 3
                                for j, x, y in zip(idx, l, r, strict=True)))
            for arm, side in (("left", l), ("right", r)):
                full = task.decks(t, arm, True)
                self.assertEqual(full, task.decks(t, arm+"0", True))
                self.assertEqual(full[1]+full[2], raw[300:])
                self.assertEqual([x[:2] for x in raw[:300]], [y[:2] for y in full[0]])
                self.assertEqual(tuple(full[0][i][2] for i in idx), side)
                self.assertEqual([i for i in range(300) if full[0][i] != raw[i]], list(idx))
                self.assertCountEqual((w[2] for w in raw[:300]), (w[2] for w in full[0]))

    def test_masks(self):
        p = task.principal_masks()
        self.assertEqual(len(p), 9)
        masks = set()
        for k, v in p.items():
            if k == "physical":
                self.assertEqual(v, ("a"*32 + "b"*32)*2)
            else:
                seed = 840163 if k == "random" else task.seed("mask", int(k[3:])-1)
                work = random.Random(seed).sample(list(range(128)), 128)
                self.assertSetEqual({i for i, t in enumerate(v) if t == "b"}, set(work[64:]))
            self.assertEqual(task.reverse_mask(task.reverse_mask(v)), v)
            self.assertEqual(v.count("a"), 64)
            masks.update((v, task.reverse_mask(v)))
        self.assertEqual(len(masks), 18)

    def test_missing_source(self):
        self.assertFalse(task.covers([(i, i % 22, 0) for i in range(23)]))
        self.assertTrue(task.covers([(i, i, 0) for i in range(23)]))


if __name__ == "__main__":
    unittest.main()
