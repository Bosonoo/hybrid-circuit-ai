"""Examiner controls for GIFTBOX. No trained weights needed."""
import copy
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g
import giftbox_grade as gg


def say(t):
    return dict(text=t,reason="end",ids=[301],blocked=0)


def perfect():
    doc=dict(inputs={},actions={},worlds={},screens=[dict(draw=d,j=j,valid=1,exact=1,
        visible="render",codes="exposure") for d in (-1,0,1) for j in range(12)])
    ok=[say("OK.") for _ in range(12)]
    for d in g.DRAWS:
        doc["inputs"][str(d)]=dict(opening=[say(g.COLOURS[d]) for _ in range(12)],
             initial="first",pause=copy.deepcopy(ok),interrupted="paused")
        for sw,r in g.HISTORIES:
            key=str(d)+str(sw)+str(r)
            doc["worlds"][key]=dict(d=d,switch=sw,route=r,reply=copy.deepcopy(ok),proof=key)
            for t,labels in enumerate(g.QUERIES):
                for q,label in enumerate(labels):
                    replies={k:[say(g.answers(d,sw,r)[q]) for _ in range(12)] for k in g.SOURCES}
                    doc["actions"][key+str(t)+str(q)]=dict(calls=[],state=key,prepared="asked",
                         question=g.signature(label),answers=replies,returned={k:"end" for k in g.SOURCES},
                         signals=[[]]*12,volts=[-1.]*12,checks=[0]*12)
    return doc


class Cases(unittest.TestCase):
    def test_deck(self):
        self.assertEqual(g.lock(),"f17db99a17392975fa0fe0b97777499a347b9f51e1886ac9ee41221212704df2")
        for d in g.DRAWS:
            for sw,r in g.HISTORIES:
                start,now,destination=g.answers(d,sw,r)
                self.assertEqual(start==now,not sw)
                self.assertEqual(g.PLACES.index(destination)==r,now=="red")
        self.assertEqual(g.choice(say("Blue case")),-1)
        self.assertEqual(g.choice(say(" RED. ")),0)
        self.assertEqual(g.choice(dict(say("red"),reason="limit")),-1)

    def test_gate(self):
        p=perfect()
        _,z=gg.summarize(p,"free")
        self.assertEqual((z["skill"],z["page"],z["starts"],z["visits"],z["opposites"]),(1,0,24,96,12))
        _,z=gg.summarize(p,"given")
        self.assertEqual((z["skill"],z["uncredited_control"]),(0,1))
        p["inputs"]["0"]["pause"][0]=say("later")
        _,z=gg.summarize(p,"free")
        self.assertEqual((z["accepted"],z["exact"],z["starts"],z["opposites"]),(552,576,23,11))
        p["inputs"]["1"]["opening"][1]=say("pencil")
        _,z=gg.summarize(p,"free")
        self.assertEqual((z["valid"],z["distinct"],z["starts"],z["opposites"]),(23,11,22,10))

    def test_repair_and_obsolete(self):
        x={k:say("red" if k in ("chosen","own") else "blue") for k in g.SOURCES}
        a=gg.pack(0,1,1,0,0,x,1,0)
        self.assertEqual((a["strict"],a["repair"],a["exchange"]),(1,1,1))
        b=gg.pack(0,1,1,0,1,x,1,0)
        self.assertEqual((b["spoil"],b["new_stale"],b["lost_present"]),(1,1,1))
        self.assertFalse(gg.pack(0,0,1,0,0,x,1,0)["strict"])
        self.assertFalse(gg.pack(-1,1,1,0,0,x,1,0)["chosen"])
        with self.assertRaises(AssertionError):
            gg.pack(0,1,1,0,0,x,0,0)

    def test_state_and_visibility(self):
        p=perfect()
        u=p["actions"]["00000"]
        u["calls"]=[1]
        with self.assertRaises(AssertionError):
            gg.summarize(p,"free")
        u["calls"]=[]
        u["state"]="changed"
        with self.assertRaises(AssertionError):
            gg.summarize(p,"free")


if __name__=="__main__":
    unittest.main()
