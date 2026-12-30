"""COATTAIN. Standard-library tests, including independent exact vertices."""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coattain import gaps, solve, check, proof


def roots(equations):
    m = len(equations)
    a = [[F(v) for v in row] for row in equations]
    for i in range(m):
        choices = [j for j in range(i, m) if a[j][i]]
        if not choices:
            return None
        j = choices[-1]
        a[i], a[j] = a[j], a[i]
        a[i] = [v/a[i][i] for v in a[i]]
        for j in range(m):
            if j != i:
                a[j] = [v-a[j][i]*w for v, w in zip(a[j], a[i])]
    return tuple(row[-1] for row in a)


def vertices(bank, d):
    k = len(bank)
    rows = [list(row)+[d] for row in zip(*bank)]
    rows.extend([-int(i == j) for i in range(k)]+[0] for j in range(k))
    points = set()
    for choice in combinations(rows, k):
        x = roots(choice)
        if x is not None and all(sum(i*j for i, j in zip(x, b)) <= b[-1] for b in rows):
            points.add(x)
    return points


class Tests(unittest.TestCase):
    def test_rank_cap(self):
        for k in range(1, 9):
            # k rivals, n rows, full alphabet, eps = 1/64.
            atoms = [tuple(int(j == i) for j in range(k)) for i in range(k)]
            atoms.append((-1,)*k)
            for n in range(1, 9):
                r = min(n, k)
                bank = tuple(tuple(int(i == j % r or i >= r) for j in range(n)) for i in range(k))
                for col in zip(*bank):
                    t = F(64+sum(col), 64*(k+1))
                    probs = [t]+[t-F(i, 64) for i in col]
                    self.assertTrue(min(probs) >= 0 and sum(probs) == 1)
                base, fixed, opt = proof(bank, 64, atoms)["values"]
                self.assertEqual((base, fixed, opt), (F(1, 1+64*r),)*2+(F(1, 65),))

    def test_incompatible_words(self):
        for n in (4, 8, 10, 30, 100):
            bank = ((2**(n-1), 2-2**(n-1)), (2-2**(n-1), 2**(n-1)))
            # a=1/2. Encode the two binary distributions as exact dyadics.
            if n < 30:
                rows = [[(1+x/2**n)/2 for x in pair] for pair in zip(*bank)]
                raw = [[a, 1-a, b, 1-b, 0., 1.] for a, b in rows]
                encoded, scale = gaps(raw, [0, 0, 1], alphabet=2)
                self.assertEqual([list(v) for v in encoded],
                                 [[x//2 for x in row] for row in bank]+[[scale, scale]])
                self.assertEqual(scale, 2**(n-1))
            atoms = [(1, -1), (-1, 1)]
            rec = proof(bank, 2**n, atoms)
            self.assertEqual(rec["values"], (F(1, 1+2**n),)*2+(F(1, 3),))
            self.assertEqual((rec["matched"], rec["support"]), (0, 2))
            # A third, always aligned stop contributes no dangerous inequality.
            stop = proof(bank+((2**n, 2**n),), 2**n, [(1, -1, -1), (-1, 1, -1)])
            self.assertEqual(rec["values"], stop["values"])

    def test_multiple_optima(self):
        # Two-dimensional active face with single-rival and mixed optima.
        # At the mixed witness no atom jointly attains both components.
        bank = ((1, 1), (1, 1))
        atoms = [(0, 1), (1, 0)]
        self.assertEqual(proof(bank, 2, atoms)["values"], (F(1, 3),)*3)
        self.assertEqual(check(bank, 2, (1, 1), ((1, 1), (1, 0), 1)), 2)
        self.assertLess(max(sum(h) for h in atoms), 2)

    def test_enumerate(self):
        rng = Random(904431)
        for j in range(180):
            k, n = 1+j % 3, 1+(j//3) % 4
            # Last constraint makes the LP bounded with signed entries.
            bank = tuple(tuple(rng.randrange(-5, 8) for _ in range(n-1))
                         +(rng.randrange(1, 8),) for _ in range(k))
            d = rng.randrange(8, 17)
            points = vertices(bank, d)
            atoms = [(1,)+(0,)*(k-1)]
            atoms.extend(tuple(rng.randrange(-1, 2) for _ in range(k)) for _ in range(4))
            height = tuple(map(max, zip(*atoms)))
            def obj(h):
                return max(sum(a*b for a, b in zip(x, h)) for x in points)
            for h in [*atoms, height]:
                self.assertEqual(solve(bank, d, h)[0], obj(h))
                self.assertEqual(solve(bank, d, h, True)[0], obj(h))
            vars_ = proof(bank, d, atoms)
            agree = any(all(v == 0 or p == q for v, p, q in zip(x, w, height))
                        for w in atoms for x in points
                        if sum(i*t for i, t in zip(x, height)) == obj(height))
            f, a = obj(height), max(map(obj, atoms))
            self.assertEqual(f == a, agree)
            self.assertEqual(vars_["values"][1:], (1/(1+f), 1/(1+a)))

    def test_bad_witness(self):
        for c in (((5,), (1,), 1), ((1,), (1,), 1), ((2,), (0,), 1), ((-1,), (1,), 1)):
            with self.assertRaises(AssertionError):
                check(((1,),), 2, (1,), c)

    def test_zero_margin(self):
        with self.assertRaises(ValueError):
            solve(((0,),), 1, (1,))


if __name__ == "__main__":
    unittest.main()
