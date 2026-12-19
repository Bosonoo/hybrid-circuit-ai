import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from prop_cases import cases,stamp
from prop_scores import FROZEN,assess,pairs
from spine_scores import contrast,MARK,HAZARDS


class PropTest(unittest.TestCase):
    def test_changed(self):
        self.assertEqual(stamp(),FROZEN)
        for a,b in zip(cases(0),cases(1),strict=True):
            self.assertEqual(a["request"].replace(a["item"],b["item"]),b["request"])
            self.assertEqual(a["person"],b["person"])

    def test_outcome(self):
        scene=next(cases(0))
        x=scene["person"]+" and the "+scene["item"]
        y=x+" "+" ".join("w"+str(j) for j in range(1196))+" "+scene["item"]
        def test(t,end="end",reply=scene["item"]):
            return assess(scene,t,end,reply,"end")
        self.assertTrue(test(x)["subject"])
        self.assertFalse(test(x)["full"])
        self.assertTrue(test(y)["full"])
        self.assertFalse(test(y,"limit")["subject"])
        self.assertFalse(test(y+" "+scene["other"])["subject"])
        self.assertFalse(test(y,reply="wrong")["full"])
        self.assertFalse(test(y.replace("w1179","w2").rsplit(" ",1)[0])["late"])

    def test_pair(self):
        rows=[]
        for side in (0,1):
            for r in cases(side):
                row=assess(r,r["person"]+" "+r["item"],"end","missing","end")
                row.update(index=r["index"],side=side)
                rows.append(row)
        self.assertEqual(pairs(rows)["subject_pairs"],8)
        rows[3]["subject"]=False
        self.assertEqual(pairs(rows)["subject_pairs"],7)

    def test_comparison(self):
        def row(k):
            cfg=dict(seed=1,spine=k,marks=MARK,code="same")
            return dict(config=cfg,run=k,mixed=412,unfamiliar=112,scope=94,paired=3,
                        first=4,last=2000,replay=True,full_pairs=0,subject_pairs=3,long_both=3,
                        **{tag:set() for tag in HAZARDS})
        a,b=row("fleck"),row("spine")
        b.update(subject_pairs=5,long_both=5)
        self.assertTrue(contrast(a,b)["passed"])
        b["replay"]=False
        self.assertFalse(contrast(a,b)["passed"])
        b["replay"]=True
        b["scope"]=86
        self.assertFalse(contrast(a,b)["passed"])
        b["scope"]=87
        b["old"].add(7)
        self.assertFalse(contrast(a,b)["passed"])


if __name__=="__main__":
    unittest.main()
