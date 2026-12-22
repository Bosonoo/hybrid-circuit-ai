"""Counterbalancing has one changed page per pair and no held words."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import versor_cases as c


class Rotation(unittest.TestCase):
    def test_counterbalance(self):
        a,b=c.v.practice(),c.practice()
        self.assertEqual(len(c.lock()),64)
        self.assertEqual(len(a),len(b))
        self.assertEqual(sum(m["page"]!=n["page"] for m,n in zip(a,b)),len(a)//2)
        self.assertEqual(sum(m["target"]!=n["target"] for m,n in zip(a,b)),960)
        self.assertTrue(all(not s["target"] or s["target"] in s["page"] for s in b))
        for key,others in (("object",c.v.JOBS),("job",c.v.ITEMS)):
            self.assertEqual(sum(x["kind"]==key and x["target"] in others for x in b),480)

    def test_fresh(self):
        sets=c.challenges()
        self.assertEqual(sets["earlier"],c.v.challenge())
        for role in ("job","object","name","line"):
            a,b=[{x[role] for x in sets[k]} for k in c.SUITES]
            self.assertFalse(a&b)
            self.assertEqual(len({x["questions"][role] for x in sets["new"]}),4)
        for x,y in zip(sets["new"][::2],sets["new"][1::2]):
            self.assertEqual(x["questions"],y["questions"])
            self.assertEqual((x["name"],x["job"],x["object"]),(y["name"],y["object"],y["job"]))

    def test_outcome(self):
        d={k:{m:dict(decks=n) for m,n in zip(c.KINDS,[12,16,8])} for k in c.SUITES}
        data=[dict(kind=k,path=p,what=w,correct=18 if k=="real" else 10,lost=1)
            for k in ("real","old","swapped") for p in ("chosen","direct","own")
            for w in (*c.v.ROLES,"all")]
        self.assertTrue(c.decision(d,data,data,192)["passed"])
        d["earlier"]["prior"]["decks"]=13
        self.assertFalse(c.decision(d,data,data,192)["passed"])


if __name__=="__main__":
    unittest.main()
