"""Independent vertex checks for BUDGETREAD and exact constructed examples."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import budgetread as br
import sourcehull as sh
from test_sourcehull import by_bases


def plain(cols, h, b):
    return by_bases([(*c,-1) for c in cols],(*h,-b))


def compare(test, old, new, rivals, b):
    cols, harms = sh.encode(old, new, rivals)
    H = tuple(map(max,zip(*harms)))
    options = []
    for h in harms:
        reference = plain(cols,h,b)
        test.assertEqual(reference,br.capped(cols,h,b))
        test.assertEqual(reference,br.capped(cols,h,b,reverse=True))
        options.append([tuple(F(sh.dot(row,a[:-1]),a[-1]*b)
                              for row in zip(*cols)) for a in reference])
    groups, _ = br.prepare(cols,harms,b)
    for mu in (F(1,4),F(1,2)):
        expected = max(sh.price([*words,(mu,)*len(H)],H)[0]
                       for words in product(*options))
        c, proof = br.solve(cols,harms,b,groups,mu,rows=len(groups)+1)
        test.assertEqual(expected,F(c["price_f"]))
        test.assertLessEqual(F(c["price_a"]),b)
        test.assertGreaterEqual(F(c["margin_witness"]),mu)
        test.assertEqual(F(c["gap"]),F(1,1+b)-1/(1+expected))


class TestLimit(unittest.TestCase):
    def test_complete_enumeration(self):
        n = 0
        for length,rivals in ((1,2),(2,1)):
            words = list(product(range(rivals+1),repeat=length))
            for j in range(1,1<<len(words),2):
                old = [w for i,w in enumerate(words) if j & (1<<i)]
                for k in range(2,1<<len(words)):
                    new = [w for i,w in enumerate(words) if k & (1<<i)]
                    for b in (1,2):
                        compare(self,old,new,rivals,b)
                        n += 2
        self.assertEqual(n,544)

    def test_binary_extremes(self):
        n = 0
        for length in range(1,6):
            words = list(product(range(2),repeat=length))
            for k in range(length+1):
                old = [w for w in words if sum(w)<=k]
                for j in range(1,length+1):
                    new = [w for w in words if sum(w)==j]
                    cols,h = sh.encode(old,new,1)
                    groups, _ = br.prepare(cols,h,1)
                    r = min(k,length-j)
                    critical = F(j-r,j+r)
                    for m in (F(1,4),F(1,2),F(1,3),F(4,5)):
                        row, _ = br.solve(cols,h,1,groups,m)
                        self.assertEqual(F(row["price_f"]),1/max(m,critical))
                        n += 1
        self.assertEqual(n,280)

    def test_exact_endpoint_and_slack(self):
        old = [(0,0),(1,0),(0,1)]
        c, h = sh.encode(old,old[1:],1)
        groups,_ = br.prepare(c,h,1)
        z,_ = br.solve(c,h,1,groups,F(1,2))
        self.assertEqual(F(z["low"]),F(1,3))
        self.assertEqual(F(z["high_witness"]),F(1,2))
        # This same bank is feasible at b=2. The adaptive requirement
        # theta is then 1/3, strictly below the witnessed 1/2.
        self.assertEqual(F(z["price_f"]),2)
        self.assertEqual(F(z["price_a"]),1)

    def test_bad_premises(self):
        c, h = sh.encode([(0,),(1,)],[(1,)],1)
        groups,_ = br.prepare(c,h,2)
        with self.assertRaises(AssertionError):
            br.solve(c,h,2,groups,F(3,4))
        with self.assertRaises(AssertionError):
            br.solve(c,h,2,groups,F(1,4),rows=1)
        with self.assertRaises(AssertionError):
            br.capped(c,h[0],0)


if __name__ == "__main__":
    unittest.main()
