"""Small independent fixtures for MATCHWEIGHT."""
from collections import Counter
from itertools import permutations, combinations, product
from pathlib import Path
from random import Random
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matchweight import SCALE, integer, levels
from matchweight_count import DOWN, extensions


def brute(n, graph, rectangle):
    pos = {e: i for i, e in enumerate(graph)}
    a, b, c, d = rectangle
    records = Counter()
    for f in permutations(range(n)):
        if all(e in pos for e in enumerate(f)):
            w = pos[a, f[a]], pos[b, f[b]], pos[f.index(c), c], pos[f.index(d), d]
            records[w] += 1
    return records


class Tests(unittest.TestCase):
    def test_counts(self):
        rng = Random(330820)
        for n in range(4, 9):
            for density in [0.2, 0.6, 0.95, 1.0]:
                rows, cols = rng.sample(range(n), 2), rng.sample(range(n), 2)
                edges = [(x, y) for x, y in product(range(n), repeat=2)
                         if (x not in rows or y not in cols) and rng.random() < density]
                rng.shuffle(edges)
                block = rows + cols
                ans = brute(n, edges, block)
                for trans in [False, True]:
                    self.assertEqual(extensions(n, edges, block, trans), ans)

    def test_values(self):
        rng = Random(6291)
        for i in [0, 1, 2**23-1, 2**23, 1 << 31, 0x7f7fffff] + [rng.getrandbits(32) for _ in range(512)]:
            if i >> 23 & 255 != 255:
                num = struct.unpack(">f", i.to_bytes(4, "big"))[0]
                self.assertEqual(integer(i), int(num * SCALE))
            else:
                with self.assertRaises(AssertionError):
                    integer(i)

    def test_all_two_control_families(self):
        v = [set(i for i in range(4) if z & (1 << i)) for z in range(16)]
        for a, b, c in product(range(16), repeat=3):
            cols = levels(DOWN[a], DOWN[b] | DOWN[c])
            for k, obs in enumerate(cols, 1):
                p = set(combinations(sorted(v[a]), k))
                q = set(combinations(sorted(v[b]), k)) | set(combinations(sorted(v[c]), k))
                x, y = p - q, q - p
                self.assertEqual(obs, (bool(p), bool(q), bool(x), bool(y),
                                       bool(x and y), len(x), len(y)))

    def test_no_splicing(self):
        # Two specialists may each cover half. No alternative covers all four.
        self.assertEqual(levels(DOWN[15], DOWN[3] | DOWN[12])[3],
                         (True, False, True, False, False, 1, 0))
        self.assertTrue(levels(DOWN[3], DOWN[5])[0][4])


if __name__ == "__main__":
    unittest.main()
