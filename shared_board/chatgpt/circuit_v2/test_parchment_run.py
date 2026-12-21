"""Examiner tests. No proposed hand operation receives information about expected words."""
import unittest
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from parchment_run import outputs,choose,PHASES,decide
from parchment_scores import marks,judge
from parchment_fit import init,KINDS


class Exam(unittest.TestCase):
    def test_transfer(self):
        models={k:init(k,1)[0] for k in KINDS}
        x=dict(menu=torch.tensor([.91,.03,.03,.03]).tolist(),original=0,context=[0.]*96,confidence=[0.]*9)
        y=dict(x,confidence=[1.]*9)
        with torch.no_grad():
            m=models["signal"]
            m.join.weight.zero_()
            m.join.bias.zero_()
            m.join.weight[0,-1]=1.
            m.returning.weight[0,0]=16.
            self.assertEqual(outputs(models,x,y)["cross"]["route"],3)
            self.assertEqual(outputs(models,x,y)["signal"]["route"],0)
            self.assertEqual(outputs(models,x,y)["context"]["route"],0)
            fake=dict(y,solo=1,goal=0,paper=1)
            self.assertEqual(outputs(models,x,y),outputs(models,dict(x,solo=1),fake))
            q=dict(choices=[x,y,x,x],controls={"quiet":x})
            r=dict(choices=[y,x,x,x],controls={"quiet":y})
            before=choose(models,q,r)["variants"]
            self.assertEqual(before[0]["exchange"],before[1]["signal"])
            self.assertEqual(before[1]["exchange"],before[0]["signal"])
            for menu in ([.21,.2,.19,.4],[0.,.7,.3,0.]):
                trial=dict(y,menu=torch.tensor(menu).tolist(),original=decide(menu))
                self.assertEqual(outputs(models,trial,x)["signal"]["route"],decide(menu))

    def test_cost(self):
        row=dict(eligible=1,solo=0,paper=1,other=1,phase="neutral",confidence=[.92])
        a=marks(row,3)
        self.assertEqual((a["needed"],a["followed"],a["high_wrong"],a["fitness"]),(1,1,1,.95))
        b=marks(dict(row,phase="change"),3)
        self.assertEqual((b["stale"],b["followed"]),(1,0))
        c=marks(dict(row,eligible=0),3)
        self.assertEqual((c["correct"],c["fitness"],c["invalid_open"]),(0,-.05,1))
        self.assertEqual(marks(dict(row,solo=1,paper=0),3)["unnecessary"],1)
        self.assertEqual(marks(row,0)["fitness"],0.)

    def test_gates(self):
        row=dict(starts=24,useful=10,direct_only=10,correct=96,total=128,
            needed=8,unnecessary=2,should_follow=5,followed=4,intact=12,correction=10,
            answer=24,unwanted=0,new_violations=0,reversible=4)
        old=dict(row,correct=90)
        def outcome(stats):
            return judge(stats,old,old,old,dict(old,correct=92))
        self.assertEqual(outcome(row)["passed"],1)
        for key,bad in (("unwanted",1),("direct_only",7),("needed",7),("unnecessary",3),
                        ("starts",23),("correct",95),("reversible",3),("correction",8),("answer",22),
                        ("should_follow",0),("followed",3)):
            self.assertEqual(outcome(dict(row,**{key:bad}))["passed"],0,key)
        self.assertEqual(outcome(dict(row,reversible=2))["motor"],1)
        self.assertEqual(outcome(dict(row,new_violations=1))["motor"],0)


if __name__=="__main__":
    unittest.main()
