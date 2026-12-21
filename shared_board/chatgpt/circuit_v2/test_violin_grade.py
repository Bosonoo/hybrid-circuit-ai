"""Check the actual case hash and grade a known pattern before any model run."""
import sys
from pathlib import Path
from collections import Counter
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from violin_cases import *
from violin_grade import audit
from violin_run import group,BATCH,SEAL


class Grading(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(lock(),SEAL)
        ids=[i for b in range(6) for i in group(b)][:WORLDS]
        self.assertEqual(set(ids),set(range(WORLDS)))
        self.assertEqual(len(ids),WORLDS)
        self.assertEqual(len(group(0)),BATCH)
        self.assertEqual({bits(j)[-2:] for j in group(0)},{(0,0),(0,1),(1,0),(1,1)})

    def test_logical_scorer(self):
        enc=lambda s:list(map(ord,s))
        tables={"branches":[],"empty":[]}
        def row(t,q,text):
            return dict(wording=t,q=q,reply=dict(text=text,ids=enc(text),blocked=0,reason="end"))
        for t in range(2):
            for q in range(8):
                tables["empty"].append(row(t,q,"unknown"))
                for j in range(WORLDS):
                    for v in TELLINGS:
                        y=gold(j)[q]
                        tables["branches"].append(dict(**row(t,q,y),j=j,telling=v,rank=1,ties=1,
                            first_gold=enc(y)[0],winner=enc(y)[0],p_gold=1.,p_winner=1.,
                            initial="a",state="b",input=signature(enc(tell(j,v)+" "+ask(t,q)))))
        tests,gate=audit(tables,enc)
        self.assertEqual(gate,dict(complete_all=64,panels=4,passed=1))
        self.assertEqual(len(tests["items"]),2048)
        self.assertTrue(all(r["separate"]==16 for r in tests["panels"]))
        self.assertFalse(any(r["keyword_all"] or r["first_all"] or r["last_all"] for r in tests["worlds"]))
        tables["branches"][0]["input"]="mismatch"
        with self.assertRaises(AssertionError):
            audit(tables,enc)

if __name__=="__main__":
    unittest.main()
