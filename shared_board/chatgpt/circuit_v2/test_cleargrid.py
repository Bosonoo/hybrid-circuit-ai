"""Controls for the training-data-only reconstructibility check."""
from itertools import permutations, product
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import cleargrid as c
from cleargrid_run import evaluate


class TestControl(unittest.TestCase):
    def test_singletons(self):
        # Replace the first symbol by a copy of the third everywhere.
        p=[(i,j,(i+(2 if j==0 else j))%5) for i,j in product(range(5), repeat=2)]
        _,known=c.reliable(5,p)
        self.assertEqual(set(known),{(i,j) for i in range(5) for j in (1,3,4)})
        self.assertTrue(all(z==(i+j)%5 for (i,j),z in known.items()))

    def test_two_rows(self):
        for n in (5,7,11):
            labels=list(range(n))
            random.Random(20).shuffle(labels)
            a,b=[tuple(labels[(i+j)%n] for j in range(n)) for i in (1,3)]
            self.assertEqual(set(c.orbit(a,b)),{tuple(labels[(i+j)%n] for j in range(n))
                                                for i in range(n)})

    def test_holes(self):
        known={(i,j):(i+j)%5 for i,j in product(range(5),repeat=2)}
        del known[4,3]
        self.assertEqual(c.remaining(5,known),{(4,3):2})

    def test_small_case_against_direct_search(self):
        # Count every possible independent relabeling of a small cyclic rule.
        n=5
        all_rows=range(n)
        p=[(i,j,(i+(1 if j==0 else j))%n) for i,j in product(all_rows,repeat=2)]
        viable=set()
        perms=list(permutations(all_rows))
        # Fix the first row and column translations as zero, reindex the
        # output so the first column is a permutation. Each translation of
        # both operands can be absorbed into that output.
        shifts=[v for v in perms if v[0]==0]
        for a,b,y in product(shifts,shifts,perms):
            f=tuple(tuple(y[(u+v)%n]for v in b) for u in a)
            if all(sum(f[i][j]!=z for k,j,z in p if k==i)<=1 for i in all_rows):
                viable.add(f)
        self.assertEqual(viable,{tuple(tuple((i+j)%n for j in order)for i in all_rows)
                                 for order in (all_rows,(1,0,2,3,4))})
        # The corruptions all hide the same two columns. The sufficient
        # reconstruction method must abstain if closure has stalled.
        with self.assertRaisesRegex(ValueError,"not enough rectangles"):
            c.solve(n,p)

    def test_refuse(self):
        with self.assertRaisesRegex(ValueError, "not a full cycle"):
            c.orbit((1,0,3,2),(0,1,2,3))
        with self.assertRaises(ValueError):
            c.reliable(5,[(0,1,1),(0,1,1)])
        with self.assertRaises(ValueError):
            c.reliable(5,[(0,j,0) for j in range(4)])

    def test_changes(self):
        for v in ("left","right"):
            for a in (0,1):
                self.assertEqual(evaluate(193051,v,a,False), evaluate(193051,v,a,True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    unittest.main()
