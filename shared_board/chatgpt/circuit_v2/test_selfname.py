"""SELFNAME assessment without a model, a language corpus or private prompts."""
import unittest
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfname_cases import (freeze,scenes,origin,grade,EVENTS,SOURCES,DRAWS,N,
                            score,summary,QUESTION)


def reply(t,why="end"):
    return dict(text=t,ids=[41],blocked=0,reason=why)


class Grade(unittest.TestCase):
    def test_locks(self):
        self.assertEqual(freeze(),"cdf6f406fb24f4e0edad87e4a8648b1566faffae922932900eb08df0d64a02c7")
        self.assertEqual(QUESTION["choice"],QUESTION["delayed"])
        self.assertEqual(len({z["job"] for z in scenes("name")}),12)

    def test_exact(self):
        r=scenes("name")[0]
        self.assertEqual(origin("name",r,reply("Serona")),"Serona")
        for s in ("Yes","J","serona","Baker","Riley.","Anne Marie","Once","X1"):
            self.assertEqual(origin("name",r,reply(s)),"")
        self.assertEqual(origin("name",r,reply("Serona","limit")),"")
        self.assertFalse(grade(r,"choice",reply("Serona","limit"),"Serona","Tovi")["exact"])
        self.assertFalse(grade(r,"choice",reply("serona"),"Serona","Tovi")["exact"])

    def test_sentence(self):
        r=scenes("sentence")[1]
        for text,valid in (("Once the farmer ran.",0),("Cava found a basket.",1),
                ("Cava held a shell.",0),("Cava called the farmer. He waved.",0),
                ("Cava ran.",0)):
            self.assertEqual(bool(origin("sentence",r,reply(text))),bool(valid))
        for t,ok in (("Cava found a basket.",1),("Cava called Tovi the farmer.",0),
                     ("Cavado found a basket.",0)):
            self.assertEqual(grade(r,"line",reply(t),"Cava","Tovi")["exact"],ok)
        self.assertTrue(grade(r,"revision",reply(r["new"]),"","")["exact"])

    def test_two_histories(self):
        traces={}
        decisions={}
        for d in DRAWS:
            a,b=("Nimita","Lovin")[::1-2*d]
            same=[reply(a)]*N
            alt=[reply(b)]*N
            empty=[reply("")]*N
            ok=[reply("OK")]*N
            rows=dict(opening=same,aside=ok,change=ok)
            for k in EVENTS:
                rows[k]=dict(direct=empty,own=same,other=alt,blank=empty)
            rows["choice"]={k:same for k in SOURCES}
            traces[str(d)]=rows
            decisions[str(d)]={k:dict(read=int(k!="choice")) for k in EVENTS}
        results=summary(score("name",traces,decisions))
        verdict=results["verdict"]
        self.assertEqual(verdict["printed"],N)
        self.assertEqual(verdict["remembered"],N)
        self.assertEqual(verdict["strict"],N)
        self.assertEqual(verdict["aimed"],0)
        self.assertEqual(verdict["overall"],0)
        self.assertEqual(results["totals"][1]["repaired"],24)
        decisions["0"]["visible"]["read"]=0
        with self.assertRaises(AssertionError):
            score("name",traces,decisions)


if __name__=="__main__":
    unittest.main()
