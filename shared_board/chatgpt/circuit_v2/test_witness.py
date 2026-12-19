"""Check roles, nontrivial ranks, arithmetic, contamination and scorer failure cases."""
import unittest
from random import Random
from itertools import islice
from collections import Counter
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import book_witness as w
import witness_audit as audit
from witness_scores import one,ALPHABET,PACKET


class Witness(unittest.TestCase):
    def test_held(self):
        rows=list(w.cases())
        audit.verify(rows)
        self.assertEqual(rows,list(w.cases()))
        self.assertEqual(64,len(set(w.names())))
        for key in ("person0","person1","thing0","thing1","owned","ask"):
            self.assertEqual(32,sum(g==key for g,*_ in rows))
        for key in ("sum1","sum3","rank3","rank6"):
            i=next(j for j,row in enumerate(rows) if row[0]==key)
            self.assertGreater(len(set(y for t,_,_,y,_ in rows if t==key)),7)
            bad=rows.copy()
            bad[i]=(*rows[i][:3],"wrong",None)
            with self.assertRaises(AssertionError):
                audit.verify(bad)

    def grade(self,callback):
        texts=[]
        results=[]
        for t,j,q,gold,alt in w.cases():
            answer=f"Who made {gold}?" if t=="ask" else gold
            reason,value=callback(t,j,answer,alt)
            results.append([[reason,[len(texts)+8]]])
            texts.append(value)
        packet=dict(rows=results,packet=PACKET,weights="test")
        meta=dict(plan=dict(config=dict(alphabet=ALPHABET,seed=3)),progress=[dict(sha256="test")])
        return one(packet,meta,"fixture",lambda ids:texts[ids[0]])

    def test_perfect(self):
        report=self.grade(lambda t,j,v,a:("end",v))
        self.assertEqual((320,32,64,64),(report["correct"],report["sixes"],report["first"],report["second"]))
        self.assertTrue(report["reason_gate"] and report["role_gate"])

    def test_position_shortcut(self):
        report=self.grade(lambda t,j,v,a:("end",a if t.startswith("thing") else v))
        self.assertEqual((128,0,64,0),(report["first"],report["second"],report["unchanged"],report["sixes"]))
        self.assertFalse(report["role_gate"])

    def test_timeout_and_bad_question(self):
        report=self.grade(lambda t,j,v,a:("limit" if t=="sum3" and j<4 else "end",v+"?" if t=="ask" else v))
        self.assertEqual((0,28),(report["ask"],report["sum3"]))
        self.assertFalse(report["role_gate"] or report["reason_gate"])

    def test_no_contamination(self):
        from book_chronicle import forbidden,reason
        from book_narrative import TRAIN,STAGE,original
        check=forbidden()
        self.assertTrue(all(check([("user",q)]) for _,_,q,_,_ in w.cases()))
        self.assertTrue(check([("assistant","Moss")]) and check([("user","A brass bell")]))
        r=Random(372714)
        for generator in (reason(r),(("exercise",v) for v in original(r))):
            items=[v for _,v in islice(generator,256)]
            self.assertGreater(sum(not check(v) for v in items),200)
        for story in (TRAIN,STAGE):
            self.assertGreaterEqual(len(story.split()),1200)


if __name__=="__main__":
    unittest.main()
