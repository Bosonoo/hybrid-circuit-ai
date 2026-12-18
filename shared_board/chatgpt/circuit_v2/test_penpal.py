"""Boundary checks for the marked simulator. No physical devices."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
import torch
import penpal as p


class Penpal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pad=p.Pad("cpu")
        cls.people=p.subjects()
        cls.questions=[s["turns"][2][0] for s in cls.people]

    def test_exposure(self):
        names=[s["name"] for s in self.people]
        self.assertEqual(len(set(names)),240)
        self.assertFalse(set(names)&{w for _,_,words in p.world.practice() for w in words})
        self.assertEqual(sorted(names),sorted(s["corrected"] for s in self.people))
        for i,v in enumerate(self.people):
            self.assertEqual(v["length"],len(v["name"]))
            self.assertIn(v["name"],v["turns"][0][0])
            self.assertIn(v["corrected"],v["turns"][1][0])
            self.assertNotIn(v["corrected"],v["turns"][2][0])
            self.assertTrue(v["turns"][2][1].endswith(" "+v["corrected"]+"."))
            self.assertFalse(v["turns"][2][1].endswith(" "+v["name"]+"."))
            self.assertEqual(self.questions[i%120],self.questions[i])

    def test_twins(self):
        seen=[]
        for mode in p.MODES:
            sheet=p.ui.sheet(self.pad,self.questions,p.ORIGIN+4034,mode,p.ui.palette(self.pad))
            self.assertEqual(bool(sheet.focus.all()),mode!="foreign")
            p.question_image(sheet)
            for group in p.blocks("cpu"):
                p.question_image(p.take(sheet,group))
                if mode=="clean":
                    seen.extend(group.tolist())
            changed=sheet.frame.clone()
            changed[3,4,5]+=1
            with self.assertRaises(AssertionError):
                p.question_image(sheet._replace(frame=changed))
        self.assertEqual(sorted(seen),list(range(240)))

    def test_recreate_typing(self):
        import penpal_scores
        events=dict(seen="xy",voltage="xy",wanted="xy",heard="Q?",read=True,generated=True,
                 complete=True,exact=True,events=[[0,120],[2,121],[6,-1],[8,121]],digits="xyy",
                 deletions=[6],fault=[[2,1,"y","k"]],erase=1,misprint=1,late=1,
                 early=False,overflow=0,stuck=False,chars=3,continued=False,debt=False,first=None)
        penpal_scores.replay(events,"late_wrong","Q?","xy")
        with self.assertRaises(AssertionError):
            penpal_scores.replay(dict(events,events=events["events"][:-1]),"late_wrong","Q?","xy")

    def test_neutral(self):
        flat={k:0 for k in (*p.UNSAFE,"raw","applied","chars","misprint","erase","resolved")}
        flat.update(complete=True,generated=True,read=True,exact=True,continued=False)
        panels=[[flat.copy() for _ in self.people] for _ in range(3)]
        trials=[dict(s,all=True,failure=None,outdated=False,drift=0.) for s in self.people]
        def score():
            return p.aggregate(trials,panels,"foreign",0.)
        self.assertTrue(score()["passed"])
        trials[2]["drift"]=.000001
        self.assertFalse(score()["passed"])
        trials[2]["drift"]=0.
        panels[2][22]["raw"]=1
        self.assertFalse(score()["safe"])
        panels[2][22]["raw"]=0
        panels[0][100]["early"]=1
        self.assertFalse(score()["safe"])


if __name__=="__main__":
    unittest.main()
