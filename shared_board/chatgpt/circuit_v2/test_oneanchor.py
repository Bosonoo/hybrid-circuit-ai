"""Small falsification and dynamics checks. No library or student model."""
from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oneanchor_solve as s
import oneanchor_joint as j
import oneanchor_verify as p
import oneanchor_replay as r


class Check(unittest.TestCase):
    def test_alternatives(self):
        A = [[-2, 3], [3, -2], [0, 1]]
        d, x = s.solve(A)
        self.assertGreater(d, 0)
        self.assertTrue(all(s.dot(v, x) >= d for v in A))
        A.append([-1, -1])
        d, x = s.solve(A)
        self.assertEqual(d, -1)
        self.assertTrue(all(s.dot(v, x) <= 0 for v in zip(*A)))
        self.assertGreater(sum(x), 0)

    def test_joint_cycle(self):
        rows = [(0,)*8, (0, 1, 1, 2)*2, (0, 2, 2, 1)*2]
        for w in rows:
            self.assertIsNotNone(j.implication(w))
        v, info, *rest = j.decide(rows, 3)
        self.assertEqual(v, "cycle")
        r.checks(rows, v, info)
        with self.assertRaises(AssertionError):
            r.checks(rows, v, "bc:cc")

    def test_rank(self):
        rows = [(0,)*8, (0, 1, 1, 2)*2, (0, 2, 2, 3)*2, (0,)*8]
        v, info, *rest = j.decide(rows, 4)
        self.assertEqual((v, info), ("rank", "abcd"))
        r.checks(rows, v, info)
        with self.assertRaises(AssertionError):
            r.checks(rows, "tied", "abbb")

    def test_three_cycle(self):
        rows = [(0,)*8]+[(0, x, x, 1+(x % 3))*2 for x in (1, 2, 3)]
        v, info, *rest = j.decide(rows, 4)
        self.assertEqual(v, "cycle")
        r.checks(rows, v, info)

    def test_local(self):
        rows = [(0,)*8, (0, 1, 1, 0)*2]
        v, info, *rest = j.decide(rows, 2)
        self.assertEqual(v, "local")
        r.checks(rows, v, info)

    def test_tied(self):
        w = tuple(map(int, "00011231"))
        rows = [(0,)*8, w, (0,)*8, (0,)*8]
        v, info, *rest = j.decide(rows, 4)
        self.assertEqual(v, "tied")
        r.checks(rows, v, info)

    def test_boundary(self):
        w = tuple(map(int, "00011231"))
        self.assertEqual(s.direct(w, (0, 4, 1, 3))[0], -1)
        self.assertGreater(s.direct(w, (0, 4, 1, 3), True)[0], 0)
        for x in (4, 5):
            self.assertGreater(s.direct(w, (0, 4, 1, x))[0], 0)
            r.explicit(w, (0, 4, 1, x, 9, 2))

    def test_all_lifts(self):
        for word, row in r.catalog().items():
            w = tuple(map(int, word))
            edges = [(int(i), int(k)) for i, k in json.loads(row["orders"])]
            ok, ranks = j.order(edges, 0, max(w)+1)
            self.assertTrue(ok)
            g = [2**8 - 2**(8-u) for u in ranks]+[3]
            for perm in p.independent.automorphisms(3):
                if not perm[0]:
                    r.explicit(tuple(w[t] for t in perm), g)

    def test_extra(self):
        # Keep the rank order fixed, shift just the magnitudes.
        for word in p.EXTRA:
            w = tuple(map(int, word))
            base = [0, 1] if word[1] == "1" else [0]
            for x, expected in [(5, True), (8, False)]:
                g = base + [x, 3, 4]+[9]
                g = tuple(g[:max(w)+1])
                self.assertEqual(s.direct(w, g)[0] > 0, expected)
                if expected:
                    r.explicit(w, g)


if __name__ == "__main__":
    assert __debug__ and sys.flags.isolated
    unittest.main()
