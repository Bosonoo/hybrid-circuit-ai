"""Comparisons of authority, instruction polarity, saturation and natural choices."""
from itertools import product
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hourmark as hm


class Checks(unittest.TestCase):
    def test_relative(self):
        # Both fixed comparisons succeed, but even a per-group cutoff fails.
        r=hm.margins([1,2,3,4])
        self.assertEqual((r["stronger"],r["authority"],r["separated"]),(1,0,0))
        r=hm.margins([3,2,1,4])
        self.assertEqual((r["stronger"],r["authority"],r["separated"]),(0,1,0))
        self.assertEqual(hm.margins([20,1,22,2])["backwards"],1)
        for x in (0,10**6):
            self.assertEqual(hm.margins([x]*4)["unresolved"],1)
            self.assertEqual(hm.threshold([hm.margins([x]*4)]),0)

    def test_common_threshold(self):
        vals=[hm.margins(z) for z in product(range(5),repeat=4)]
        for k in range(23):
            items=vals[k::23]
            exact=max(sum(r["lower"]<t<=r["upper"]for r in items)for t in range(7))
            self.assertEqual(hm.threshold(items),exact)
        self.assertEqual(hm.threshold([hm.margins([0,5,0,5]),hm.margins([5,6,5,6])]),1)
        self.assertEqual(hm.threshold([hm.margins([0,5,0,5]),hm.margins([4,6,4,6])]),2)

    def test_causes(self):
        n=hm.classify
        self.assertEqual(n(1,2,0),"unwanted")
        self.assertEqual(n(0,1,0),"refused")
        self.assertEqual(n(0,3,0),"wrong_job")
        self.assertEqual(n(3,2,0),"wrong_link")
        self.assertEqual(n(2,2,0),"read_loss")
        self.assertEqual(n(1,1,1),"correct")
        self.assertRaises(AssertionError,n,2,3,1)

    def test_four(self):
        # Quotation order and targets must agree with the announced crossings.
        for i in (1,2,3):
            for j in range(24):
                sets=[hm.base.cases.block(i,j,p) for p in hm.EXAMS]
                for m,s in enumerate(sets):
                    self.assertEqual([a[1] for a in s],[a[1] for a in sets[0]])
                    for k in range(0,16,4):
                        questions=[a[0].split('"')for a in s[k:k+4]]
                        self.assertTrue(all(len(v)==5 for v in questions))
                        a,b,c,d=[(v[1],v[3])for v in questions]
                        self.assertEqual((a,b),(d,c))
                        self.assertEqual(a,b[::-1])
                        if m in (1,2):
                            self.assertEqual([v[0].split('"')[1::2]for v in s[k:k+4]],
                                             [v[0].split('"')[1::2]for v in sets[0][k:k+4]])


if __name__=="__main__":unittest.main()
