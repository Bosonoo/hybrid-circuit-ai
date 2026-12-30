"""Independent small vertex and full-product checks for SOURCEHULL."""
from fractions import Fraction as F
from itertools import combinations, product
from math import lcm
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sourcehull as sh


def inverse_columns(rows):
    matrix = [list(map(F, line)) for line in rows]
    for j in range(len(rows)):
        nonzero = next((i for i in range(j, len(rows)) if matrix[i][j]), None)
        if nonzero is None:
            return
        matrix[j], matrix[nonzero] = matrix[nonzero], matrix[j]
        matrix[j] = [v/matrix[j][j] for v in matrix[j]]
        for i in range(len(rows)):
            if i != j:
                matrix[i] = [v-matrix[i][j]*u for v,u in zip(matrix[i],matrix[j])]
    return tuple(row[-1] for row in matrix)


def by_bases(cols, harm):
    # Enumerate every square system of active inequalities, including the
    # nonnegativity equations. No adjacency test or dominance preprocessing.
    m = len(cols)
    lines = [(*a,b) for a,b in zip(zip(*cols),harm)]
    lines += [tuple(int(i == j) for j in range(m))+(0,) for i in range(m)]
    seen = set()
    for subset in combinations(lines, m):
        a = inverse_columns(subset)
        if a is None or any(sum(v*z for v,z in zip(a,r)) < r[-1] for r in lines):
            continue
        scale = lcm(*(x.denominator for x in a))
        seen.add(tuple(int(x*scale) for x in a)+(scale,))
    return sorted(seen)


def by_full_search(test, old, new, r):
    cols, incoming = sh.encode(old, new, r)
    groups = []
    for w in incoming:
        ref = by_bases(cols, w)
        test.assertEqual(ref, sh.vertices(cols, w))
        test.assertEqual(ref, sh.vertices(cols, w, reverse=True))
        groups.append([tuple(sum(F(x,a[-1])*s for x,s in zip(a,row)) for row in zip(*cols))
                       for a in ref])
    H = tuple(map(max, zip(*incoming)))
    values = [sh.price(points, H)[0] for points in product(*groups)]
    return "inf" if None in values else str(max(values))


class SourceHull(unittest.TestCase):
    def test_all_small(self):
        tested = 0
        for slots, rivals in ((1,2),(2,1)):
            universe = list(product(range(rivals+1), repeat=slots))
            others = universe[1:]
            for i in range(1 << len(others)):
                old = [universe[0]]+[w for k,w in enumerate(others) if (i>>k)&1]
                for j in range(2,1 << len(universe)):
                    new = [w for k,w in enumerate(universe) if (j>>k)&1]
                    ref = by_full_search(self, old, new, rivals)
                    got = sh.bound(old, new, rivals)
                    self.assertEqual(ref, got["factor"])
                    again = sh.bound(old[::-1]*2, new[::-1]*2, rivals, reverse=True)
                    self.assertEqual(got, again)
                    tested += 1
        self.assertEqual(tested, 136)

    def test_two_letter_extremes(self):
        x, y = (1,0), (0,1)
        self.assertEqual(sh.bound([(0,0)],[x,y],1)["factor"],"1")
        b = sh.bound([(0,0),x,y],[x,y],1)
        self.assertEqual(b["factor"],"inf")
        self.assertGreater(F(b["example2"]),2047)

    def test_simplex(self):
        for k in range(1,8):
            old = [(v,) for v in range(k+1)]
            b = sh.bound(old,old,k)
            self.assertEqual(b["factor"],str(k))

    def test_rays(self):
        val, x, t, _ = sh.price([(-1,1),(1,-1)], (1,1))
        self.assertIsNone(val)
        self.assertEqual(x,(1,1))
        self.assertEqual(t,0)
        a = sh.price([(-1,1),(2,-1)], (1,1))[0]
        self.assertEqual(a,5)

    def test_degenerate_bases(self):
        rng = Random(783110)
        for _ in range(100):
            cols = [(1,)*5]+[tuple(rng.randrange(-1,2) for _ in range(5)) for _ in range(3)]
            harm = tuple(rng.randrange(-1,2) for _ in range(5))
            expected = by_bases(cols, harm)
            self.assertEqual(expected, sh.vertices(cols, harm))
            self.assertEqual(expected, sh.vertices(cols, harm, reverse=True))

    def test_refuse_missing_target(self):
        with self.assertRaises(AssertionError):
            sh.bound([(1,0)],[(1,1)],1)
        with self.assertRaises(AssertionError):
            sh.bound([(0,0)],[(1,1)],1,rows=1)


if __name__ == "__main__":
    unittest.main()
