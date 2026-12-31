"""Synthetic PIVOTFRAME checks. No fitted predictions."""
from pathlib import Path
from itertools import combinations
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import pivotframe as p


class Frames(unittest.TestCase):
    def setUp(self):
        self.cells=[(0,0,0),(0,1,1),(1,0,2),(1,1,3),(0,2,3),(2,0,1),(2,2,2)]
        self.changes={0:(4,5)}
        self.rest=set(range(1,7))
        self.full=p.points(6,self.cells,self.changes,self.rest)
        self.assertEqual(self.full[0][1],{(1,2,3),(4,5,6)})

    def act(self,ok,fixed=True):
        frame=p.points(6,self.cells,self.changes,ok)
        return p.score({},set(self.changes) if fixed else set(),ok,frame,self.full)

    def test_missing_and_absent(self):
        for ok,want in ((set(),(0,0)),({1,2},(1,0)),({1,2,3},(1,1))):
            meas,rows,h,j=self.act(ok)
            self.assertEqual((meas["H"],meas["J"]),want)
            self.assertEqual(rows[0]["opposite"],3 if want[1] else -1)
        empty=self.act(self.rest,False)[0]
        self.assertEqual((empty["complete"],empty["frames"]),(0,0))

    def test_repeated_symbol(self):
        for z in (1,2,4,5):
            adjusted=list(self.cells)
            adjusted[3]=(1,1,z)
            corners,rects=p.points(6,adjusted,self.changes,{1,2,3},True)[0]
            self.assertEqual(corners,{(1,2)})
            self.assertFalse(rects)
        self.assertFalse(p.points(6,self.cells,{0:(1,5)},{1,2,3})[0][0])

    def test_disjoint_starts(self):
        first,second=self.act({1,2,3}),self.act({4,5,6})
        self.assertTrue(first[0]["J"] and second[0]["J"])
        self.assertFalse(first[-1]&second[-1])
        self.assertEqual(self.act(set())[0]["J"],0)

    def test_ties_and_order(self):
        supports=[[0,1],[2,3],[4,5],[6,7]]
        for reverse in [True,False]:
            hits=p.two.stable([5,5,1,1,2,2,3,23],supports,[5,1,2,3],reverse)
            self.assertEqual(hits,{0,1,2})
            self.assertEqual(self.act(hits-{0})[0]["J"],0)

    def test_all_subsets(self):
        for n in range(7):
            for sub in combinations(self.rest,n):
                a=self.act(set(sub))
                self.assertEqual(a[-1],{(0,*t)for t in self.full[0][1] if set(t)<=set(sub)})
                self.assertEqual(a[-2],{(0,*t)for t in self.full[0][0] if set(t)<=set(sub)})


if __name__=="__main__":
    unittest.main()
