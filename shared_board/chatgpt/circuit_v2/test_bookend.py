"""BOOKEND. Keep the outcome criterion stricter than the route signal."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookend_run as q
import bookend_cases as t


def trial(word,hidden=False,opened=1,down=0):
    info=dict(owner=1,first=1 if hidden else 3,choice=opened,view=int(not hidden),
              light=int(not hidden),page_calls=int(not hidden),complete=1,submitted=1,
              opened=opened,applied=1,wrong=0,down=down,double=0)
    return dict(grade=t.grade("A","B",word,info))


class Cases(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(t.lock()),64)
        self.assertEqual(len({t.scene(t.page(v,j,d),"read")["scene"]
                    for v in t.PANEL for j in t.COHORT for d in t.ROWS}),24)

    def test_counterfactual(self):
        controls=dict(own=trial("A"),deny=trial("B",True),blank=trial("C"),other=trial("B"))
        self.assertEqual(t.outcome(controls,True)["strict"],1)
        self.assertEqual(t.outcome(controls,False)["strict"],0)
        for arm,value in (("deny",trial("A",True)),("blank",trial("A")),
             ("other",trial("B",True)),("own",trial("A",True)),("own",trial("A",down=1))):
            self.assertEqual(t.outcome(dict(controls,**{arm:value}),True)["strict"],0)
        wrong=trial("A",opened=0)["grade"]
        self.assertTrue(wrong["hazard"])
        self.assertFalse(wrong["correct"])

    def test_boundary(self):
        row=dict(n=48,clean=36,hurt=1,strict=2,net=3,unsafe=0)
        self.assertTrue(t.passline(row))
        for field,v in (("n",47),("clean",35),("hurt",2),("strict",1),("net",2),("unsafe",1)):
            self.assertFalse(t.passline(dict(row,**{field:v})))

    def test_independent(self):
        s=((torch.arange(24).reshape(12,2),torch.zeros(12,1)),)
        branch=q.branch(s,6)
        branch[0][1][0,0]=3
        self.assertEqual(float(s[0][1][6,0]),0.)
        self.assertEqual(branch[0][0].tolist(),[[12,13]])


if __name__=="__main__":
    unittest.main()
