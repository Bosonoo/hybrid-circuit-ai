"""Synthetic unit checks. None loads any measured weights."""
import unittest
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from satchel_cases import KEYS,COMMON,plan,stamp
from satchel_run import variant,arm_banks
from satchel_scores import summarize,verdict


class Satchel(unittest.TestCase):
    def test_counterfactual(self):
        self.assertEqual(stamp(),"f811bddd147c9b5c5f2b7b2d4e3de287912face1387051b36fd20c3c4de80cfd")
        for kind in KEYS:
            a=plan(kind)
            self.assertEqual(len(a),12)
            for x,y in zip(a[::2],a[1::2],strict=True):
                self.assertEqual(x["text"].replace(x["expected"],"#"),y["text"].replace(y["expected"],"#"))
                self.assertNotEqual(x["expected"],y["expected"])

    def test_restore(self):
        def given(y):
            return tuple((torch.arange(12)[:,None]+i+y,torch.zeros(12,3)) for i in range(4))
        before,after=given(10),given(0)
        for which,mask in (("links",[0,0,1,0]),("panel",[0,0,0,1]),("restore",[0,0,1,1])):
            state=variant(after,before,2,which)
            self.assertEqual([int(torch.equal(x[0],y[0])) for x,y in zip(state,before,strict=True)],mask)
        self.assertTrue(torch.equal(variant(after,before,2,"swap")[-1][0][0],before[-1][0][1]))
        self.assertTrue(torch.equal(variant(after,before,0,"restore")[-1][0],after[-1][0]))
        self.assertRaises(ValueError,variant,after,before,1,"panel")
        self.assertEqual(arm_banks("barebriefbase"),0)
        self.assertEqual(arm_banks("bareballadlarge"),1)
        self.assertEqual(arm_banks("onceballadlarge"),2)

    def test_cancellation(self):
        rows=[dict(condition="reset",attribute="job",wording=0,pair=0,side=i,margin=v,
                   exact=1-i,foil=i,stopped=1,blocked=0,output="same",kept=0,gap=0.) for i,v in enumerate((4,-4))]
        summary,m=summarize(rows)
        self.assertEqual(m,[0.])
        self.assertEqual(summary["both"],0)
        self.assertEqual(summary["same"],1)

    def test_joint(self):
        results={m:(dict(exact=0),[0.]*36) for m in COMMON}
        results["assistant"][0]["exact"]=8
        results["restore"]=(dict(exact=6),[.75]*24+[0.]*12)
        self.assertTrue(verdict(results)["behaviour"])
        self.assertTrue(verdict(results)["signal"])
        results["swap"][0]["exact"]=1
        self.assertFalse(verdict(results)["behaviour"])
        results["restore"][1][1]=0.
        self.assertFalse(verdict(results)["signal"])


if __name__=="__main__":
    unittest.main()
