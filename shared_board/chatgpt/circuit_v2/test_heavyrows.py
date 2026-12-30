"""HEAVYROWS proof tests without SciPy, neural weights, or downloaded data."""
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heavyrows as hr
import rowload as rl


class Proof(unittest.TestCase):
    def test_single(self):
        # Sharp construction, every row has +m and then -h.
        m, h = F(4, 5), F(1, 10)
        rate = (m+h)/(1+m)
        self.assertEqual(rate, F(1, 2))
        self.assertEqual((1-rate)*m-rate, -h)
        self.assertEqual(hr.restricted([(m, -h)], rate, 0, 1), 0)
        self.assertEqual(hr.restricted([(m, -h)], rate-F(1, 10**18), 0, 1), 1)
        self.assertEqual(hr.restricted([], F(1, 3)), 0)

    def test_three(self):
        # Three distinct one-hot rows entirely changed to a fourth glyph.
        # The following conservative endpoints are valid with G=1.
        probes = [(F(41, 50), -F(1, 10))]*3
        cut = F(23, 50)
        self.assertEqual(rl.packing(probes, cut, 0, 1), 1)
        self.assertEqual(hr.restricted(probes, cut, 0, 1), 3)
        self.assertEqual(hr.restricted(probes[:2], cut, 0, 1), 2)
        self.assertEqual(hr.restricted(probes[:1], cut, 0, 1), 1)

    def test_equalities(self):
        triple = [(F(4, 5), -F(1, 10))]*3
        # Restricted margins 1/2. Minimal path length is exactly one.
        self.assertEqual(hr.restricted(triple, F(23, 50), 0, 1), 2)
        # A large admissible error removes the conclusion.
        self.assertEqual(hr.restricted(triple, F(23, 50), F(1, 4), 1), 0)

    def test_random_banks(self):
        r = random.Random(509230)
        # Each task has one shared four-way position and a common trivial stop.
        # Choose valid lower (some pre query) and upper (a post dual mixture)
        # witnesses with exact arithmetic. Deliberately include non-sharp scores.
        for case in range(600):
            n = r.randrange(1, 9)
            def simplex(k, high=1):
                parts = [r.randrange(3) for _ in range(k)]
                parts[r.randrange(k)] += high
                return [F(x, sum(parts)) for x in parts]
            old = [simplex(4, 20) for _ in range(n)]
            rates = [F(r.randrange(11), 10) for _ in range(n)]
            for j in range(n):
                if max(old[j][:-1]) > F(7, 10) and case % 3 == 0:
                    rates[j] = F(r.randrange(7, 11), 10)
            new = [[(1-t)*a+t*b for a, b in zip(x, (0, 0, 0, 1))] for x, t in zip(old, rates)]
            pairs = []
            for y in range(3):
                other = [k for k in range(4) if k != y]
                low = max(min(row[y]-row[k] for k in other) for row in old)
                q = simplex(n, 4)
                low = max(low, min(sum(v*(row[y]-row[k]) for v, row in zip(q, old)) for k in other))
                high = max(row[y]-row[-1] for row in new)
                dual = simplex(3, 8)
                high = min(high, max(sum(u*(row[y]-row[k]) for u, k in zip(dual, other))
                                     for row in new))
                if low > 0 and high < 0:
                    pairs.append((low, high))
            for pc in (0, 25, 50, 75):
                cut = F(pc, 100)
                actual = sum(t > cut for t in rates)
                self.assertLessEqual(hr.restricted(pairs, cut, 0, 1), actual)
                self.assertLessEqual(rl.packing(pairs, cut, 0, 1), actual)


if __name__ == "__main__":
    unittest.main()
