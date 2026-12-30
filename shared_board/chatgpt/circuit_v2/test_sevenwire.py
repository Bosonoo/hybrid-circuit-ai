"""Seven-level certificate checks and controls."""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import markwire_cases as mc
import sevenwire as sw
import sevenwire_check as tests
import sevenwire_verify as verify


class TestSeven(unittest.TestCase):
    def test_injection(self):
        a = verify.witness()
        self.assertEqual(len(a), 20)
        self.assertEqual(sum(r["pairs"] for r in a), 37519)
        self.assertEqual(verify.witness(True), a)

    def test_negative(self):
        with sw.PAGES.open("r", encoding="ascii", newline="") as f:
            data = csv.reader(f)
            next(data)
            rows = [tuple(map(int, v)) for v in data]
        with self.assertRaises(AssertionError):
            verify.verify(rows[:-1])
        with self.assertRaises(AssertionError):
            verify.verify([*rows, rows[0]])
        i = next(i for i, v in enumerate(rows) if v[:4] == (1, 0, 0, 0))
        # A preliminary center outside the low three values is forbidden.
        rows[i] = (*rows[i][:4], 4)
        with self.assertRaises(AssertionError):
            verify.verify(rows)

    def test_first_gap(self):
        data = verify.catalog(31)
        self.assertTrue(all(v["covered"] for v in data if v["m"] <= 30))
        with self.assertRaises(ValueError):
            sw.Book(87, 31)
        # A different history with the same number of channels does fit.
        self.assertGreater(sw.Book(86, 31).cap, 0)

    def test_product_inverse(self):
        for k, m in ((8,3), (11,4), (14,5)):
            b = sw.Book(k,m)
            for j in range(m+1):
                n = 0
                for v, z in product(range(2**(k-m)+1), range(2**j)):
                    point = tuple(b.forward(v, z, j))
                    self.assertEqual(b.back(point, j), (v, z))
                    n += 1
                self.assertEqual(n, (2**(k-m)+1) * 2**j)

    def test_omission(self):
        self.assertEqual(len(tests.guards()), 10)
        self.assertEqual(sw.unused(6), 4)
        with self.assertRaises(AssertionError):
            sw.unused(7)

    def test_extra_color(self):
        b = sw.Book(14,5)
        i = tuple(b.forward(512, 31, 5))
        self.assertEqual(b.back(i, 5), (512, 31))
        self.assertNotEqual(i, tuple(b.forward(0, 31, 5)))

    def test_worked_example(self):
        w, _ = mc.build(4, 0, [(2, 3)]*9 + [(0, 1)]*6)
        b = sw.Book(14, 5)
        masks = [(1 << j) - 1 for j in range(6)]
        for src, expected in ((512, (64, 110, 89, 530, 1314, 8517)),
                              (0, (0, 3, 24, 171, 1600, 8803))):
            cells = tuple(sum(7**i*digit for i, digit in enumerate(b.forward(src, s, j)))
                          for j, s in enumerate(masks))
            self.assertEqual(cells, expected)
        for idle in (0, 1):
            logs = []
            def trace(reader, sites, floor):
                logs.append(tuple(reader.skips))
            vals = list(sw.simulate(w, 14, 5, idle, lambda i,h: -1, K=4, trace=trace))
            self.assertEqual(logs[-1], (6, 6, 6, 6, 5))
            self.assertEqual(len(vals), 15)
            self.assertEqual(tuple(a > 0 for a in vals[-1]), (True, False, False, False))

    def test_product_envelope(self):
        for i in range(1, 501):
            cap, shape = sw.optimal(i)
            self.assertEqual(sum(shape), i)
            self.assertLessEqual(cap**5, 16**i)
            if i >= 2:
                self.assertEqual(cap.bit_length() - 1, 4*i//5)
        for row in verify.catalog():
            self.assertEqual(row["covered"], int(5*row["k"] <= 14*row["m"]))

    def test_large_population(self):
        for m, k in ((3,8), (5,14)):
            w, _ = mc.build(5, 0, [(1, 2)]*(k-m) + [(0, 2)]*(m+1))
            extra = 10**32
            noise = lambda j,h: 1 if (j+h)%2 else -1
            for idle in (0,1):
                out = sw.simulate(w, k, m, idle, noise, extra, 1, "beyond")
                for signs, bits in zip(out, mc.forward(w, k+1)[1:], strict=True):
                    for a,b in zip(signs,bits+(0,),strict=True):
                        self.assertGreaterEqual(a*(2*b-1), F(1, 28*(extra+5)**2))


if __name__ == "__main__":
    unittest.main()
