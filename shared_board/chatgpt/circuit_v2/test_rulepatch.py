"""Pre-fit invariants. No forward passes, measurements or parameter updates."""
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import factortable_cases as orig
import factortable_train as base
import rulepatch_cases as c
import rulepatch_train as r


class Design(unittest.TestCase):
    def test_all_arms(self):
        from itertools import product
        self.assertEqual(set(c.order()), set(product(orig.TABLES, orig.STARTS, c.ARMS)))
        self.assertEqual(len(set(c.name(*j) for j in c.order())), 36)
        self.assertNotEqual(orig.PREFIX, c.PREFIX)
        for j in c.order():
            with self.assertRaises(ValueError):
                orig.name(*j)
        with self.assertRaises(ValueError):
            c.decks(c.TABLES[0], "rule")

    def test_sparse_opposition(self):
        for i, table in enumerate(c.TABLES):
            all_four = [c.decks(table, arm, True) for arm in c.ARMS]
            self.assertEqual(orig.signature(all_four), r.PANEL_HASHES[i])
            self.assertEqual(all_four[:2], all_four[2:])
            a, b = all_four[:2]
            old = orig.decks(table, "rule", True)
            self.assertEqual(a[1:], old[1:])
            self.assertEqual(b[1:], old[1:])
            changed = []
            for p, (x, y, z) in enumerate(zip(*[d[0] for d in (a, b, old)], strict=True)):
                self.assertEqual(x[:2], y[:2])
                self.assertEqual(y[:2], z[:2])
                if x != y:
                    self.assertEqual(len({x[2], y[2], z[2]}), 3)
                    changed.append(p)
                else:
                    self.assertEqual(x, z)
            self.assertEqual(len(changed), 23)
            for deck in (a, b, old):
                for j in range(3):
                    self.assertEqual(sorted(deck[0][q][j] for q in changed), list(range(23)))
                self.assertEqual(sorted(v[2] for v in deck[0]), sorted(v[2] for v in old[0]))
            self.assertEqual(c.signature(c.assignment(table)), r.DESIGNS[i])

    def test_impossible(self):
        with self.assertRaises(ValueError):
            c.transversal([(i % 23, i // 23, 0) for i in range(300)])

    def test_isolated(self):
        import torch
        t = r.engine()
        self.assertIs(base.fc, orig)
        self.assertIs(t.fc, c)
        self.assertIsNot(base, t)
        self.assertEqual(t.MAX_SECONDS, 36000)
        for seed in c.STARTS:
            table = c.TABLES[c.STARTS.index(seed)]
            baseline, *_ = base.make((table, seed, "rule"))
            labels = set()
            for arm in c.ARMS:
                cfg, net, opt, xx, yy = t.make((table, seed, arm))
                self.assertEqual(len(xx), 2)
                self.assertEqual([len(y) for y in yy], [300, 115])
                self.assertEqual(cfg["inputs"], baseline["inputs"])
                self.assertEqual(cfg["init"], baseline["init"])
                self.assertNotEqual(cfg["labels"], baseline["labels"])
                self.assertEqual(cfg["parameters"], 22144)
                self.assertEqual(cfg["adamw_decay"], 0 if arm.endswith("0") else .2)
                self.assertEqual(sum(v.numel() for v in net.parameters()), 22144)
                self.assertIsInstance(opt, torch.optim.AdamW)
                labels.add(cfg["labels"])
            self.assertEqual(len(labels), 2)
        self.assertIs(base.fc, orig)


if __name__ == "__main__":
    base.setup()
    unittest.main()
