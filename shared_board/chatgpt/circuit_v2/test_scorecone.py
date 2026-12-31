"""Reference tests for SCORECONE. Standard library only."""
from itertools import combinations
from math import gcd
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecone_math as m


MODES = ("equal", "separate", "free")


def different(rows, mode):
    # Use the ordinary three-dimensional strict solver to request nonnegative
    # gains, or constrain two coordinates to be identical by substitution.
    if mode == "separate":
        rows = rows + [(1, 1, 1), (0, 1, 0), (0, 0, 1)]
    elif mode == "equal":
        rows = [(a, b+c, 0) for a, b, c in rows]+[(1, 2, 0), (0, 1, 0)]
    ok, cert = m.separator(rows)
    m.verify_separator(rows, ok, cert)
    return ok


def exhaustive(data, mode):
    """Separate every nonempty index subset, no charts or sweeps."""
    for n in range(len(data), 0, -1):
        for sub in combinations(data, n):
            rows = [r for k in sub for r in data[k]]
            if different(rows, mode):
                return n
    return 0


def box(a, b, c, d):
    # In the free chart with X positive, use coordinates Y/X and Z/X.
    return [(1, 0, 0), (-a, 1, 0), (b, -1, 0), (-c, 0, 1), (d, 0, -1)]


class ScoreCone(unittest.TestCase):
    def check_every(self, data):
        for j, mode in enumerate(MODES):
            local, group, w = m.best(data, mode)
            self.assertEqual(len(group), exhaustive(data, mode))
            for i, v in data.items():
                self.assertEqual(i in local, m.reach(v)[j])
                self.assertEqual(i in local, different(v, mode))
            if w:
                self.assertEqual(gcd(*w), 1)
                self.assertEqual(group, {i for i, v in data.items() if all(m.linear(w, r) > 0 for r in v)})
            r = {k: v[::-1] for k, v in reversed(data.items())}
            l, g, _ = m.best(r, mode, reverse=True)
            self.assertEqual(l, local)
            self.assertEqual(len(g), len(group))

    def test_minimal_dependencies(self):
        for v in [[(0, 0, 0)],
                  [(1, 0, 0), (-5, 0, 0)],
                  [(1, 0, 0), (0, 1, 0), (-1, -9, 0)],
                  [(1, 0, 0), (0, 1, 0), (0, 0, 1), (-2, -9, -3)]]:
            ok, cert = m.separator(v)
            self.assertFalse(ok)
            self.assertEqual(len(cert), len(v))
            m.verify_separator(v, ok, cert)
            self.assertEqual(m.reach(v), (False, False, False))
            for part in combinations(v, len(v)-1):
                if part:
                    self.assertTrue(m.separator(list(part))[0])

    def test_empty(self):
        self.check_every({})

    def test_nested_touching(self):
        self.check_every({0: box(0, 1, 0, 1), 1: box(0, 1, 0, 1), 2: box(0, 3, 0, 2),
                          3: box(1, 2, 1, 2), 4: box(-3, 0, -3, 1), 5: box(-9, -8, -9, 8)})

    def test_tiled_and_crossing(self):
        self.check_every({0: box(-1, 1, -9, 9), 1: box(-9, 9, -1, 1),
                          2: box(1, 4, -1, 7), 3: box(-9, 9, 1, 2),
                          4: box(-6, 0, -1, 1), 5: box(-3, 0, -7, 5)})

    def test_six_charts(self):
        self.check_every({0: [(-1, 0, 0)], 1: [(1, 0, 0)], 2: [(2, 1, 1)],
                          3: [(0, 1, -1)], 4: [(0, -1, 1)], 5: [(0, 0, -1)]})

    def test_thin_unbounded(self):
        t = 10**83
        # t < z/x < t+1/t, no binary64 interior around this location.
        p = [(1, 0, 0), (-t, 0, 1), (t*t+1, 0, -t)]
        self.check_every({0: p, 1: [(-t-1, 0, 1)], 2: [(-t, 0, 1)]})
        self.assertEqual(m.reach(p), (True, True, True))

    def test_null_and_cuts(self):
        self.check_every({0: [(0, 0, 0)], 1: [(0, -1, 0)],
                          2: [(1, 1, 1), (0, 1, 0)], 3: [(0, -1, 1)]})
        self.assertEqual(m.reach([(0, -1, 1)]), (False, True, True))
        self.assertEqual(m.reach([(0, -1, 0)]), (False, False, True))

    def test_random_exhaustions(self):
        rng = random.Random(316047)
        for _ in range(120):
            data = {i: [tuple(rng.randint(-4, 4) for _ in range(3))
                        for _ in range(rng.randint(1, 9))] for i in range(rng.randint(1, 6))}
            self.check_every(data)


if __name__ == "__main__":
    unittest.main()
