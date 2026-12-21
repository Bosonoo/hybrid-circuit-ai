"""Development controls. No trained story or real screen."""
import unittest
from pathlib import Path
import os
from foldback_cases import (scenes,assess,pages,EVENTS,SOURCES,compare,opening,excerpt)
from foldback_run import stimulus,load,atlas
from ribbon_port import SheetAlphabet


def record(text):
    return dict(text=text,reason="end",blocked=0)


def drafts():
    return [dict(draft=record(("There" if x["side"] else "Here")+" is "+x["name"]+".\n"+
                              "more words now "*405)) for x in scenes()]


class Pages(unittest.TestCase):
    def test_content(self):
        r=drafts()
        a=pages(r,"own")
        b=pages(r,"other")
        for j in range(12):
            self.assertEqual(len(a[j]),288)
            self.assertEqual(a[j^1],b[j])
            self.assertNotIn("\n",a[j])
            self.assertEqual(a[j].count(" "),pages(r,"shuffle")[j].count(" "))
            self.assertEqual(sorted(a[j]),sorted(pages(r,"shuffle")[j]))
        self.assertEqual(excerpt("a\nb","last",0),"a b")
        self.assertEqual(opening(" 'Ava's...")[0],"Ava's")
        self.assertEqual(opening("123 "),("",[]))

    def test_reversal(self):
        def trial(follow,spoil):
            all_rows=[]
            for h in EVENTS:
                for m in SOURCES:
                    ans=dict(prop=[],name=[],first=[],visible=[])
                    for j,d in enumerate(scenes()):
                        material=m in ("own","other")
                        v=d["twin"] if m=="other" else d["name"]
                        first="There" if d["side"]^int(m=="other") else "Here"
                        obj=d["alt"] if h=="change" else d["obj"]
                        ans["prop"].append(record("no" if spoil and j==0 and m=="own" else obj))
                        ans["name"].append(record((v if follow else d["name"]) if material else ""))
                        ans["first"].append(record(first if material else ""))
                        ans["visible"].append(record(v if material else ""))
                    all_rows.extend(assess(drafts(),ans,m,h))
            return compare(all_rows)["verdict"]
        self.assertEqual(trial(False,False)["reading"],1)
        self.assertEqual(trial(False,False)["useful"],1)
        self.assertEqual(trial(True,False)["min_strict"],0)
        self.assertEqual(trial(False,True)["useful"],0)

    @unittest.skipUnless("CIRCUIT_V2_HOME" in os.environ,"calibrated optics needed")
    def test_light(self):
        h=Path(os.environ["CIRCUIT_V2_HOME"])
        w,_=load(h/"v2keywaylens","lines")
        bank,_=atlas(h)
        port=SheetAlphabet(h/"v2books/edition1/alphabet.json")
        typed=["","A","Near the water, a boy with a book.","X"*72,"abc!"*72,"A?"*144]
        cues,proof=stimulus(w["light"],bank,port,typed)
        self.assertTrue(all(k["exact"] for k in proof))
        self.assertEqual(cues[0],[2,3])
        self.assertEqual(cues[-1][0],2)
        self.assertEqual(cues[-1][-1],3)
        self.assertTrue(all(k>=8 for x in cues for k in x[1:-1]))


if __name__=="__main__":
    unittest.main()
