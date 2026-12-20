import unittest
import torch
import math
from hinge_cases import lock,rows,score,SETS
from hinge_train import purpose,opposition,ANSWER,GOLD,CODE
from spindle_train import purpose as base

class Hinge(unittest.TestCase):
    def test_reserve(self):
        self.assertEqual(lock(),"b1c75a2897b44844108b6624f775ac13cdf693366cc62369155e642d2d7e09e0")
        for trial in SETS:
            a=list(rows(trial))
            self.assertEqual(len(a),48 if trial in SETS[:3] else 12)
            for d in a:
                self.assertNotEqual(d["role"],d["keep"])
                self.assertNotIn(d["new"],d["values"])

    def test_loss(self):
        v=torch.zeros(16,5,40,requires_grad=True)
        goals=torch.ones(16,5,dtype=torch.int64)
        goals[6,3]=ANSWER|GOLD|14
        goals[7,1]=ANSWER|GOLD|15
        wrong=torch.tensor([[3,15],[1,14]])
        plain,t=purpose(v,goals,"plain",wrong)
        ref,r=base(v,goals)
        self.assertTrue(torch.equal(plain,ref))
        self.assertTrue(torch.equal(t,r))
        changes,_=purpose(v,goals,"rival",wrong)
        (changes-plain).backward()
        self.assertEqual(v.grad.count_nonzero(),4)
        self.assertLess(v.grad[6,3,14],0)
        self.assertGreater(v.grad[7,1,14],0)
        self.assertAlmostEqual(float(opposition(v,goals&CODE,wrong).detach()),math.log(1+2*math.exp(2)),5)

    def test_no_credit_for_acknowledging(self):
        d=next(rows("direct"))
        word=lambda s:dict(reason="end",text=s)
        a=dict(open=word("OK"),apply=[word("OK"),word(d["old"]),word(d["same"])])
        a["leave"]=list(a["apply"])
        self.assertEqual(score(d,"direct",a)["complete"],0)
        a["apply"][1]=word(d["new"])
        self.assertEqual(score(d,"direct",a)["strict"],1)
        a["leave"][2]=word(d["new"])
        self.assertEqual(score(d,"direct",a)["complete"],0)
