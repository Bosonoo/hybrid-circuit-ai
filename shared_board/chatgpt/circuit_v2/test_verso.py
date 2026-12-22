"""VERSO. Challenge coverage and strict gates."""
import sys
from pathlib import Path
import unittest
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import verso_cases as t


class Check(unittest.TestCase):
    def test_disjoint(self):
        train=t.practice()
        self.assertEqual(len(t.lock()),64)
        self.assertEqual(t.lock(),t.lock())
        self.assertEqual(Counter(x["kind"] for x in train),dict.fromkeys(t.ROLES,1024))
        self.assertEqual(Counter(x["kind"] for x in train if x["blank"]),dict.fromkeys(t.ROLES,64))
        self.assertEqual(sum(x["release"] for x in train),960)
        for x in train:
            if not x["blank"]:
                self.assertIn(x["target"],x["page"])

    def test_reverse(self):
        values=t.challenge()
        self.assertEqual(len(values),48)
        for x,y in zip(values[::2],values[1::2]):
            self.assertEqual((x["questions"],x["name"],x["job"],x["object"]),
                         (y["questions"],y["name"],y["object"],y["job"]))
            self.assertNotEqual(x["page"],y["page"])
            self.assertEqual(Counter(x["page"]),Counter(y["page"]))
        self.assertEqual(len({x["job"] for x in values}),48)

    def test_pairs(self):
        rows=[dict(j=x["j"],side=x["side"],what=k,spelling=1,strongest=1,reader_on=1)
                             for x in t.challenge() for k in t.ROLES]
        self.assertEqual(t.diagnostic(rows)["decks"],24)
        next(x for x in rows if x["what"]=="object")["spelling"]=0
        self.assertEqual(t.diagnostic(rows)["decks"],23)
        self.assertEqual(t.diagnostic(rows)["names"],24)

    def test_gate(self):
        lab=dict(real=dict(decks=16),swapped=dict(decks=8))
        data=[dict(kind=k,path=p,what=w,correct=18 if k=="real" else 10,lost=1)
            for k in ("real","old","swapped") for p in ("chosen","direct","own")
            for w in (*t.ROLES,"all")]
        self.assertTrue(t.decision(lab,data,192)["passed"])
        self.assertFalse(t.decision(lab,data,191)["passed"])
        for x in data:
            if x["kind"]=="real" and x["path"]=="own" and x["what"]=="job":
                x["correct"]-=1
        self.assertFalse(t.decision(lab,data,192)["passed"])


if __name__=="__main__":
    unittest.main()
