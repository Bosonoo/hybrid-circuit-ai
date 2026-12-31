"""Compare the secondary optimizer with brute force on small graphs."""
from itertools import permutations, product, combinations
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exception_sources import Audit


def all_sets(n, edges):
    index = {p: k for k, p in enumerate(edges)}
    return [frozenset(index[u] for u in enumerate(p))
            for p in permutations(range(n))
            if all(u in index for u in enumerate(p))]


def score(data, choice):
    return sum(any(p <= choice for p in target) for target in data)


class TestAudit(unittest.TestCase):
    def test_bad_graphs(self):
        for n, edges in ((2, [(0,0), (1,0)]),
                         (2, [(0,0), (0,0), (1,1)]), (1, [(0,0), (1,1)])):
            with self.assertRaises(AssertionError):
                Audit(n, edges)

    def test_partial_matchings(self):
        # (0,1) and (1,2) are separately viable. Forcing both leaves
        # no edge incident on row two in the sole remaining column.
        edges = [(0,0), (1,1), (2,2), (0,1), (1,0), (1,2), (2,1)]
        for backwards in (False, True):
            a = Audit(3,edges,backwards)
            for edge in (3,5):
                self.assertTrue(a.complete(frozenset([edge])))
            for pair in ((0,3), (3,1), (3,5)):
                self.assertIsNone(a.complete(frozenset(pair)))
            h = {p: legal for _,p,legal in a.support((0,2))}
            self.assertFalse(h[frozenset([3,5])])
            bad = [[frozenset([3,5])]]
            self.assertEqual(a.optimum(bad)[0], 0)

    def test_skip(self):
        edges = [(0,0), (1,1), (0,1), (1,0)]
        a = Audit(2,edges)
        x = frozenset([0,1])
        y = frozenset([2,3])
        for order in ([[], [x], [y], [y]], [[y], [y], [x], []]):
            got, witness, _ = a.optimum(order)
            self.assertEqual((got, witness), (2,y))
        self.assertEqual(a.optimum([[],[]])[0], 0)

    def test_against_permutations(self):
        rng = Random(710245)
        for n in range(2,7):
            for trial in range(5):
                cells = list(product(range(n), repeat=2))
                edges = [p for p in cells if p[0] == p[1] or
                         (trial and rng.random() < trial/6)]
                rng.shuffle(edges)
                sets = all_sets(n,edges)
                for reverse in (False,True):
                    a = Audit(n, edges, reverse)
                    for i,j in combinations(range(len(edges)), 2):
                        b = frozenset((i,j))
                        alt = [m for m in sets if b <= m]
                        got = a.complete(b)
                        if alt:
                            self.assertIn(got, alt)
                        else:
                            self.assertIsNone(got)
                    classes = []
                    for r,c in cells:
                        if (r,c) in edges:
                            continue
                        found = set()
                        current = []
                        for pos, pair, legal in a.support((r,c)):
                            i,j = divmod(pos,len(edges))
                            self.assertEqual(pair, {i,j})
                            self.assertEqual((edges[i][0],edges[j][1]), (r,c))
                            self.assertEqual(legal, any(pair <= m for m in sets))
                            if legal:
                                found.add(pair)
                                current.append(pair)
                        self.assertTrue(found)
                        self.assertTrue(all(sum(pair <= m for pair in found)==1 for m in sets))
                        classes.append(current)
                    for chance in (0.0, 0.2, 0.6, 1.0):
                        events = [[p for p in g if rng.random() < chance] for g in classes]
                        expected = max(score(events,m) for m in sets)
                        value, witness, _ = a.optimum(events)
                        self.assertIn(witness, sets)
                        self.assertEqual(value, expected)
                        self.assertEqual(value, score(events,witness))


if __name__ == "__main__":
    assert sys.flags.isolated and __debug__
    unittest.main()
