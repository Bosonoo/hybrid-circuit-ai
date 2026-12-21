"""Held questions and examiner bookkeeping. No private data required."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import captioner_cases as c


def raw(name,correct=True):
    return dict(name=1,object=1,job=int(correct),triplet=int(correct),
                name_other=1,name_donor=int(name),draw=0,j=0)


class Test(unittest.TestCase):
    def test_exact_page(self):
        z=[[f"{d} row {j}\n"+300*"X" for j in range(c.N)] for d in (0,1)]
        self.assertEqual(c.opening(z,0,"blank"),[""]*12)
        self.assertEqual(c.opening(z,1,"twin"),c.opening(z,0,"own"))
        self.assertEqual(c.opening(z,1,"next")[-1],c.opening(z,1,"own")[0])
        self.assertEqual(c.opening(z,1,"own")[0],"1 row 0 "+"X"*280)
        self.assertIsNone(c.source(0,3,"direct"))

    def test_questions(self):
        q=c.questions("return")
        self.assertEqual(q["original"][-1],c.questions("carry")["original"][-1])
        self.assertEqual(q["practice"][-1],"Which occupation did I mention? One word.")
        self.assertEqual(len(set(x for style in q.values() for x in style)),9)
        for x in q["common"]:
            self.assertTrue(x.startswith("Please tell me just the "))
        self.assertEqual(c.seal(),c.seal())

    def test_both_directions(self):
        yes=raw(1)
        bad=raw(1,False)
        a=c.pair([yes,yes],[yes,bad])
        self.assertEqual((a["eligible"],a["moved"],a["kept"]),(1,1,0))
        self.assertEqual(c.pair([yes,yes],[yes,yes])["kept"],1)
        self.assertEqual(c.pair([yes,yes],[yes,raw(0)])["moved"],0)

    def test_repair_and_cost(self):
        old=[raw(0,j<8) for j in range(24)]
        new=[raw(0,j<12) for j in range(24)]
        self.assertEqual(c.compare(new,old)["candidate"],1)
        new[-2]["name"]=0
        self.assertEqual(c.compare(new,old)["candidate"],1)
        new[-1]["name"]=0
        self.assertEqual(c.compare(new,old)["candidate"],0)

    def test_fault_conditions(self):
        z={p:dict(changes=[dict(move=k,candidate=1,name_net=0,object_net=0)
                           for k in c.MOVES],pairs=[dict(style="original",eligible=1,
                           moved=int(j<3),kept=int(j<2)) for j in range(4)]) for p in c.PANELS}
        self.assertEqual(c.decision(z)["paired"],1)
        z["carry"]["changes"][0]["object_net"]=-2
        z["return"]["changes"][-1]["candidate"]=0
        d=c.decision(z)
        self.assertEqual([d[k] for k in ("view","phrasing")],[0,0])


if __name__=="__main__":
    unittest.main()
