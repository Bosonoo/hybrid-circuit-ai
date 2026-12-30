"""Exhaustive small dictionaries and boundary cases for WORDCOVER."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wordcover import evaluate


class WordTest(unittest.TestCase):
    def test_exact_signed_full(self):
        count = 0
        for length, choices in ((2, 3), (3, 2)):
            pool = list(product(range(choices), repeat=length))
            for mask in range(2, 1 << len(pool)):
                words = [x for j, x in enumerate(pool) if mask & (1 << j)]
                v = evaluate(words, rivals=3)
                self.assertEqual(v, evaluate(words[::-1]+[words[-1]], rivals=3))
                count += 1
        self.assertEqual(count, 764)

    def test_single(self):
        self.assertEqual(evaluate([(1, 0), (1, 0), (0, 0)])["factor"], "1")

    def test_incompatible(self):
        v = evaluate([(1, 0), (0, 1)])
        self.assertEqual((v["reason"], v["two"], v["factor"]), ("missing", "inf", "inf"))

    def test_two_three(self):
        v = evaluate([(1, 0), (2, 0)])
        self.assertEqual((v["reason"], v["two"], v["factor"]), ("constant", "2", "inf"))

    def test_four(self):
        v = evaluate([(i, i, i) for i in range(1, 5)])
        self.assertEqual((v["reason"], v["two"], v["factor"]), ("cover", "2", "4"))

    def test_fractional(self):
        words = [(1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 2, 2)]
        v = evaluate(words)
        self.assertEqual(v["factor"], "2")
        # No two words cover all six labels here.
        self.assertFalse(any(all(a != b for a, b in zip(x, y)) for x in words for y in words))

    def test_assumptions(self):
        with self.assertRaises(ValueError):
            evaluate([(1, 0), (0, 1)], rivals=1)
        with self.assertRaises(AssertionError):
            evaluate([(1, 0), (0, 1)], rows=1)
        with self.assertRaises(AssertionError):
            evaluate([(0, 0)])


if __name__ == "__main__":
    unittest.main()
