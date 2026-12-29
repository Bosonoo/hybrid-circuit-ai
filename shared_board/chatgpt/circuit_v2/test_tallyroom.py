"""TALLYROOM. Deterministic splits and deliberately wrong contextual strategies."""
from pathlib import Path
import sys, unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tallyroom_counts as grade
from tallyroom_counts import c, pin, LEVELS


class Controls(unittest.TestCase):
    def test_prefixes(self):
        stamps = set()
        for i in (1,2,3):
            rows = c.deck(i)
            stamps.add(c.audit(i))
            for left, right in zip(rows[::2],rows[1::2],strict=True):
                self.assertEqual(left[3][1:],right[3][1:])
                self.assertNotEqual(left[3][0],right[3][0])
                for p, r, text in c.probes(*left[:2]):
                    q = c.problem(p,left[1],r)
                    self.assertEqual(str(grade.operation(q)),q["result"])
                    self.assertEqual(q["math"],text)
                    self.assertNotIn(grade.operation(q),[left[4]-left[5],left[4]+left[5]])
        self.assertEqual(len(stamps),3)

    def score(self, mode):
        solo, later, field = {}, {}, {}
        for group,p in enumerate(LEVELS):
            for j in range(12):
                for r in (0,1):
                    q = c.problem(p,j,r)
                    x = dict(ended=1,bad=0,sent=1,symbol=pin("unknown"),ok=0,stamp=pin(q),
                             initial=pin("a"),base=pin("b"),request=pin(q["math"]))
                    solo[p,j,r] = x
                    for prior in (0,1):
                        key = group%2,j,prior
                        field[key] = j%2
                        answer = c.problem(p,j, r if mode=="solve" else prior)["result"]
                        later[key+(p,r)] = dict(x,symbol=pin(answer))
        table,pairs = grade.details(solo,later,field)
        return grade.counts(table,pairs)[0]

    def test_context_shortcut(self):
        score = self.score("follow")
        self.assertEqual([score[k]for k in ("match_ok","oppose_ok","link","both_pairs")],[96,0,48,0])
        self.assertEqual(grade.flags(score),dict(shortcut=1,assistance=0))
        self.assertFalse(grade.flags(dict(score,link=5))["shortcut"])
        self.assertFalse(grade.flags(dict(score,oppose_ok=81))["shortcut"])

    def test_transfer(self):
        score = self.score("solve")
        self.assertEqual(grade.flags(score),dict(shortcut=0,assistance=1))
        self.assertEqual(score["both_pairs"],48)
        self.assertEqual(score["link"],0)
        self.assertFalse(grade.flags(dict(score,both_pairs=4))["assistance"])
        self.assertFalse(grade.flags(dict(score,alone_ok=89))["assistance"])

    def test_raw_and_bounds(self):
        r = dict(ended=1,bad=0,sent=1,symbol=pin("3"))
        self.assertEqual(grade.correct(r,3),1)
        for field, value in (("sent",0),("ended",0),("bad",1),("symbol",pin("30"))):
            self.assertEqual(grade.correct(dict(r,**{field:value}),3),0)


if __name__ == "__main__":
    unittest.main()
