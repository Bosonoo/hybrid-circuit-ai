"""Refusing a direct answer, getting it wrong and using the file are different events."""
import unittest
from collections import defaultdict
from samepage_scores import marks,rule,summarise,TRIALS,MESSAGES


class Cards(unittest.TestCase):
    def test_arms(self):
        one=dict(direct=dict(route=3,exact=0),views=[dict(route=0,exact=1)]*2)
        self.assertEqual(marks(one,1,True)["useful"],1)
        self.assertEqual(marks(one,1,False)["useful"],0)
        waited=dict(one,direct=dict(route=2,exact=1))
        r=marks(waited,1,True)
        self.assertEqual((r["raw"],r["direct"],r["offered"],r["responded"]),(1,0,1,0))
        r=marks(dict(one,views=[]),0,True)
        self.assertEqual((r["files"],r["noise"],r["responded"]),(1,1,0))

    def test_decision(self):
        high=dict(useful=16,repair=20,spoil=20,costly=4,responded=192,moved=13,side_unsafe=0)
        self.assertEqual(rule(high,256)["passed"],1)
        for bad in (dict(spoil=15),dict(moved=12),dict(useful=15),dict(costly=5),dict(side_unsafe=1)):
            self.assertEqual(rule(dict(high,**bad),256)["passed"],0)

    def test_within(self):
        cells={}
        for j in range(TRIALS):
            for b in (0,1):
                for v in range(len(MESSAGES)):
                    for d in (0,1):
                        base=dict(direct=dict(route=3 if d else 0,exact=int(v<=5)),views=[dict(route=0,exact=1)]*2)
                        x=marks(base,1,True)
                        cells[j,b,v,d]=dict(x,moved=x["useful"])
        t=defaultdict(list)
        summarise(t,{},cells)
        self.assertEqual(t["totals"][0]["new_spread"],32)
        self.assertEqual(t["totals"][0]["wording"],1)
        self.assertEqual(t["totals"][1]["wording"],0)
        self.assertEqual(t["interruption"][0]["initiated"],256)


if __name__=="__main__":
    unittest.main()
