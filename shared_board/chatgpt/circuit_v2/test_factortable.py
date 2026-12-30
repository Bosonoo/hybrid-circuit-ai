"""Independent toy and old-table checks. No access to the new held panels."""
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grover_cases as old
import factortable_cases as fc
import factortable_grade as sc
import factortable_layout as gl


class Controls(unittest.TestCase):
    def test_assignments(self):
        self.assertEqual(len(fc.order()), 36)
        for i in range(4):
            jobs = fc.order()[i*9:(i+1)*9]
            self.assertEqual(len({a[:2] for a in jobs}), 9)
        for t in fc.TABLES:
            regular, shuffled = fc.decks(t, "rule"), fc.decks(t, "permute")
            self.assertEqual(regular, fc.decks(t, "rule0"))
            self.assertEqual(shuffled, fc.decks(t, "permute0"))
            self.assertEqual(regular[1], shuffled[1])
            self.assertNotEqual(regular[0], shuffled[0])
            self.assertCountEqual([i[2] for i in regular[0]], [i[2] for i in shuffled[0]])

    def test_archived_coverage(self):
        cells = sum(old.deck(), [])
        points, mirror = gl.layout(cells)
        self.assertEqual(len(points), 36319)
        self.assertEqual(mirror.count(-1), 20381)
        self.assertEqual(sum(u < v and v >= 300 for _, _, u, v in points), 7969)
        self.assertGreater(sum(cells[a][2] == cells[b][2] for a, b, _, _ in points), 0)
        self.assertTrue(all({cells[u][2], cells[v][2]}.isdisjoint({cells[a][2], cells[b][2]})
                            for a, b, u, v in points))
        self.assertEqual(gl.fixed()["physical"], ("a"*32+"b"*32)*2)
        bits = gl.fixed()["random"]
        self.assertEqual(bits.count("a"), 64)
        self.assertEqual({j for j, v in enumerate(bits) if v == "a"},
                         set(random.Random(840163).sample(range(128), 128)[:64]))

    def test_symbols(self):
        for n in (1, 17, 352, 353, 1101, 20381):
            words = [j % 24 for j in range(n)]
            self.assertEqual(gl.unpacked(gl.packed(words), n), words)
        with self.assertRaises(AssertionError):
            gl.decode("abc.", 3)

    def test_macro_and_misses(self):
        self.assertEqual(sc.macro([1, 1, 0], np.array([1, 3, 0])), F(2, 3))
        self.assertIsNone(sc.macro([0], np.array([0])))
        # Two targets. Row zero is incorrect but has two repaired copies.
        # For row one the natural outcome is a tie, with one more tied output.
        ref = np.zeros(529, dtype=int)
        ref[:6] = [3, 23, 5, 0, 7, 9]
        truth = ref.copy()
        truth[:2] = [8, 6]
        assigned = truth.copy()
        assigned[:2] = [5, 4]
        targets = np.array([0, 0, 0, 1])
        donor = np.array([2, 3, 4, 4])
        right = np.array([3, 4, 3, 5])
        patt = np.array([8, 8, 5, 23])
        row, exact = sc.margins(targets, patt, donor, right, truth, ref, assigned)
        self.assertEqual(row["repaired"], 2)
        self.assertEqual(row["spoiled"], 0)
        self.assertEqual(row["ties"], 1)
        self.assertEqual(row["retained"], 2)
        self.assertEqual(row["available"], 3)
        self.assertEqual(exact["rule"], F(1, 3))
        self.assertEqual(exact["taught"], F(1, 6))
        self.assertEqual(exact["clean"], F(1, 4))
        self.assertEqual(exact["exceptions"], F(1, 4))
        self.assertEqual(exact["repeat"], F(0))

    def test_independent_expected_rectangle(self):
        labels = np.arange(529) % 23
        u = np.array([4, 3, 5, 2])
        v = np.array([5, 6, 9, 2])
        z = sc.relations(u, v, np.array([4, 1, 5, 2]), np.array([5, 6, 23, 2]),
                         labels, labels, labels)
        self.assertEqual((z["dual"], z["different"], z["dual_different"]), (2, 3, 1))
        self.assertEqual(z["ties"], 1)

    def test_strict_inequalities(self):
        self.assertFalse(F(9, 10) > F(90, 100))
        self.assertTrue(F(3, 4) >= F(75, 100))
        self.assertFalse(F(3, 4)-F(1, 4000000) >= F(75, 100))
        self.assertEqual(sc.ppm(F(3, 4)-F(1, 4000000)), 750000)


class OldTableReplay(unittest.TestCase):
    def test_guard(self):
        import tempfile
        import factortable_exam as ex
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(AssertionError):
                ex.verify_cohort(Path(root))

    def test_order(self):
        import torch
        import grover_run as base
        import crossseat_run as old_exam
        import factortable_exam as ex
        torch.set_num_threads(1)
        torch.manual_seed(226859)
        deck = old.deck()
        xs = [torch.tensor([[a+1, b+24, 47] for a, b, _ in ds]) for ds in deck]
        net = base.Small()
        cells = sum(deck, [])
        edges = gl.layout(cells)
        record = ex.readout(net, xs, cells, edges)
        self.assertEqual(record, ex.readout(net, xs, cells, edges, True))
        _, s = net(xs[0][:, :2])
        h = torch.cat((*s[0], *s[1]), dim=1)
        signs = old_exam.masks(h, False)
        for k, original in zip(gl.KINDS, ("both", "random", "calibrated")):
            newer = record["splits"][k]
            self.assertEqual(newer["bits"], gl.mask(signs[original].tolist()))
            self.assertEqual(newer["forward"][0], gl.code([
                old_exam.apply(net, torch.where(signs[original], h[l:l+1], h[r:r+1]),
                               xs[0][0:1, 2:], False).item()
                for l, r, _, _ in edges[0][:gl.CHUNK]]))
        self.assertNotEqual(gl.mask((~signs["both"]).tolist()), gl.mask(signs["flip_both"].tolist()))


if __name__ == "__main__":
    unittest.main()
