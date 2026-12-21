"""AUTOGRAPH tests. No checkpoint dependency."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
from autograph_cases import (STEPS,rows,lock,EVENTS,NOTES,PANELS,assess,N,OWNER)
from autograph_course import (episode,ROWS,ANSWER,EDGE,FACT,CODE,TICKS,SEAL,pack,NAMES)


def item(t):
    return dict(text=t,ids=[11],reason="end",blocked=0)


def events(k):
    data={}
    assigned=k=="assigned"
    for d in range(1 if assigned else 2):
        result={field:[] for field in ("opening",*NOTES,*(OWNER if assigned else EVENTS))}
        for j,r in enumerate(rows(k)):
            who=r["given"] if assigned else ("Auro","Bimor")[d]
            line=who+" the "+r["job"]+" found the "+r["item"]+"."
            responses={"opening":"OK" if assigned else who if k in ("word","name") else line,
              "immediate":who,"later":who,"hypothesis":who,"change":r["new"],"object":r["item"],
              "job":r["job"],"continue":line,"other":"OK","suppose":"OK","replace":"OK"}
            for f in result:
                result[f].append(item(responses[f]))
        data[str(d)]=result
    return data


class Assess(unittest.TestCase):
    def test_matched_pairs(self):
        self.assertEqual(lock(),SEAL)
        for k in PANELS:
            x=assess(k,events(k))
            self.assertEqual(x["totals"]["passed"],1)
            self.assertEqual(x["totals"]["both_success"],N)
        a=events("word")
        a["0"]["later"][0]=item("Bimor")
        a["1"]["other"][1]=item("Correct")
        a["1"]["replace"][2]["reason"]="limit"
        q=assess("word",a)["totals"]
        self.assertEqual(q["both_recall"],10)
        self.assertEqual(q["both_whole"],9)
        self.assertEqual(q["twin"],1)

    def test_withdrawal_and_ownership(self):
        a=events("begin")
        for j,r in enumerate(rows("begin")):
            a["0"]["hypothesis"][j]=item(r["alt"])
        z=assess("begin",a)["totals"]
        self.assertEqual((z["passed"],z["misled"],z["both_whole"]),(0,12,0))
        z=events("word")
        z["0"]=z["1"]
        t=assess("word",z)["totals"]
        self.assertEqual((t["valid"],t["both_distinct"],t["passed"]),(24,0,0))

    def test_training_pair(self):
        for index in range(64):
            a,panel,k,event,marked=episode(1,index)
            b,c=panel
            self.assertEqual(b[1],c[1])
            self.assertEqual(marked,int(b!=c))
            if marked:
                self.assertTrue(any(n in c[0] for n in NAMES))
            if k=="assigned":
                self.assertFalse(marked)
                self.assertEqual(a[0][1],"OK")
        self.assertEqual(6144,len(ROWS)*STEPS)

    def test_teacher_is_not_an_input(self):
        def stub(v):
            return [ord(c)+8 for c in v]
        text=[("User request","Haven"),("Other","OK")]
        data=np.array(pack(text,stub))
        marked=(data&ANSWER)!=0
        self.assertEqual(int(marked.sum()),9)
        self.assertTrue(((data&CODE)==(np.where(marked,data^ANSWER^EDGE^FACT,data)&CODE)).all())
        self.assertEqual(((data&CODE)==2).sum(),2)
        self.assertTrue(len(data)<TICKS)


if __name__=="__main__":
    unittest.main()
