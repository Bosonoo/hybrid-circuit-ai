"""Verify the two-question upper bound and its limits on public rows."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bearings as b


def row(gold,right,who="x"):
    return dict(prefix=who,word=gold,answer=gold if right else "wrong",correct=right,
                among_five=1,domain=right)


class Bearings(unittest.TestCase):
    def test_union(self):
        x=row("right",1)
        y=row("right",0)
        self.assertEqual(b.merge(x,y)["either"],1)
        self.assertEqual(b.merge(y,x)["gains"],1)
        self.assertEqual(b.merge(y,x)["both"],0)
        self.assertEqual(b.merge(y,y)["lost_top5"],1)
        with self.assertRaises(AssertionError):
            b.merge(x,row("right",0,"other"))
        with self.assertRaises(AssertionError):
            b.merge(x,row("different",1))

    def test_already_has_the_clues(self):
        z=[b.components([1,1,1,1,0,1,1,1],j) for j in range(64)]
        self.assertEqual(sum(v["red_missing"] for v in z),16)
        self.assertEqual(sum(v["routes_missing"] for v in z),16)
        self.assertEqual(sum(v["complete"] for v in z),0)
        self.assertEqual(sum(b.components([1]*8,j)["separate"] for j in range(64)),16)

    def test_can_select_only_with_keys(self):
        z={(t,w,j,q):row(b.v.gold(j)[q],int(w==b.v.WORDINGS[q%2]))
           for t in b.v.TELLINGS for w in b.v.WORDINGS for j in range(64) for q in range(8)}
        t=b.summarize({},z)
        self.assertEqual([x["shared"] for x in t["shared"]],[0,0,64,0])
        self.assertTrue(all(x["main"]==x["alternate"]==256 and x["best"]==64 for x in t["limits"]))

    def test_change(self):
        self.assertEqual(b.compare(row("a",1),row("b",1))["right"],1)
        self.assertEqual(b.compare(row("a",1),row("a",0))["disturbed"],1)


if __name__=="__main__":
    unittest.main()
