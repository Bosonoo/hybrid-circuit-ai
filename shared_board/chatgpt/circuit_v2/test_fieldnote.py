"""Synthetic controls for the FIELDNOTE recount, no private data or network."""
from pathlib import Path
from itertools import combinations,product
from collections import Counter
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

from fieldnote import compare_within,compare,form,expected,tally,screen,partner,paths


def case(j,correct,read):
    return dict(j=j,form=form(j),valid=1,forecast=correct,ask=read,saw=read,
         success=1,unassisted=1-read,regained=0,proof=1-correct,lost=0,switched=0,
         stale=0,plus_names=0,plus_other=0,plus_all=0,sources=0,risk=0)


class Routing(unittest.TestCase):
    def test_all_pairs(self):
        group=[case(j,(j//4)%2,1-(j//4)%2) for j in range(32)]
        self.assertTrue(all(partner(partner(j))==j and j!=partner(j) for j in range(32)))
        r=compare_within(group)
        self.assertEqual(r["disjoint"]["complete"],16)
        self.assertEqual(r["all"]["target"],64)
        self.assertEqual(tally(group)["excess"],8)
        for q in group:
            q["saw"]=q["forecast"]
        self.assertEqual(compare_within(group)["disjoint"]["reversed"],16)

    def test_stratification(self):
        # A spurious perfect aggregate when only wording matters.
        rows=[case(j,int(form(j)>1),int(form(j)<=1)) for j in range(32)]
        s=tally(rows)
        self.assertEqual((s["read_bad"],s["excess"]),(16,0))
        self.assertFalse(compare_within(rows)["all"]["informative"])
        for r in rows:
            r["valid"]=0
        self.assertEqual(tally(rows)["arrangements"],1)
        self.assertEqual(compare([])["target"],0)

    def test_exact(self):
        groups={0:[case(j,j%2,int(j<2)) for j in range(5)],
                1:[case(j,int(j==2),int(j==1)) for j in range(4)]}
        numbers,hist=expected(groups)
        visits=Counter(sum(1-g[k]["forecast"] for g,p in zip(groups.values(),a) for k in p)
             for a in product(combinations(range(5),2),combinations(range(4),1)))
        self.assertEqual(hist,visits)
        self.assertAlmostEqual(float(numbers),1.95)

    def test_eligibility(self):
        r=dict(active=1,has_prediction=1,reached=1,wanted_file=1,consult=1,verified=1,
               gained=1,lost_after=0,switched=1,forecast=0,right=1,unassisted=0,stale=0)
        v=dict(risk=0,exact_names=1,chat=1,cancel=1,change=1)
        def result():
            return paths(r,v,{"strict":1},{"strict":1},{"unassisted":1})
        self.assertEqual(result()["plus_all"],1)
        v["risk"]=1
        self.assertEqual(result()["plus_all"],0)
        r.update(has_prediction=0,gained=0,switched=0)
        self.assertEqual((result()["valid"],result()["proof"]),(0,0))

    def test_minimum(self):
        report=dict(new_unsafe=0,lost_chat=0,lost_cancel=0,lost_change=0,lost_replace=0)
        r=dict(good=4,bad=4,excess=1,proof=4,lost=2,risk=0)
        d=dict(informative=4,target=3,reversed=1)
        self.assertEqual(screen(r,d,0,report,1)["screen"],1)
        self.assertEqual(screen(r,d,0,report,0)["screen"],0)
        self.assertEqual(screen(r,d,1,report,1)["screen"],0)
        d["informative"]=3
        self.assertEqual(screen(r,d,0,report,1)["screen"],0)


if __name__=="__main__":
    unittest.main()
