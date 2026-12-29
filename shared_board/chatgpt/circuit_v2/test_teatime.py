"""Branch, censoring, cap, quiet and paired score tests without live weights."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_counts as c

class Test(unittest.TestCase):
    def setUp(self):
        self.good=dict(ended=1,bad=0,raw=1,sent=1,rank=1,words=3,card="abc",natural=1,useful=1,pieces=4,answer="abc")
        self.quiet=dict(ended=1,bad=0,raw=0,sent=0,rank=0,words=0,card="none",natural=0,useful=0,pieces=1,answer="none")
        self.lines=[dict(self.quiet if k==4 else self.good,j=j,k=k,role=r,ok=1)for j in range(16)for k,r in enumerate(c.ROLES)]

    def test_fixed(self):
        self.assertEqual(c.audit(),"60eb0f1ddb59b0981c9f2a789adf30c021ec422cea94bd097feb2cc92fd31ff5")
        self.assertEqual(sum(c.distinct(x["j"],x["k"])for x in self.lines),72)
        self.assertEqual(c.combine(self.lines)["minimum"],1)
        self.assertTrue(all(c.outcome(x)==1 for x in self.lines))

    def test_silence(self):
        x=self.lines[4]
        for update in (dict(sent=1),dict(raw=1),dict(bad=1),dict(ended=0),dict(pieces=2)):
            self.assertFalse(c.outcome(dict(x,**update)))
        x["ok"]=0
        self.assertFalse(c.combine(self.lines)["minimum"])
        self.assertFalse(c.outcome(dict(self.quiet,role="social")))

    def test_short(self):
        for update in (dict(ended=0),dict(bad=1),dict(useful=0),dict(natural=0)):
            self.assertFalse(c.outcome(dict(self.good,role="reason",**update)))

    def test_spoils(self):
        other=[dict(x)for x in self.lines]
        for k in (0,6,5,11):other[k]["ok"]=0
        change=c.contrast(self.lines,other)
        self.assertEqual(change["active"]["spoiled"],3)
        self.assertEqual(c.contrast(other,self.lines)["active"]["repaired"],3)
        score=c.combine(other)
        self.assertEqual((score["complete"],score["pairs"],score["final_pairs"]),(14,7,7))
        self.assertEqual(score["both"],53)
        self.assertEqual(score["floor"],7)


if __name__=="__main__":unittest.main()
