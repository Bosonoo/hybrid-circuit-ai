import unittest
import numpy as np
from hashlib import sha256
from canopy_scores import grade,decision


class EventTest(unittest.TestCase):
    def click(self,stage="new",choice=0,intent=0,mask=False):
        a=np.array([[0,0,0 if mask else 1,1,1 if mask else 0],[0,0,0,0,0]],dtype=np.float32)
        r=dict(steps=2,proof=sha256(a.tobytes()).hexdigest(),actions=sha256(a[:,:3].tobytes()).hexdigest(),
           covered=int(mask),peak=int(mask),contact=int(not mask),held=0,first=1,hidden=1,verified=int(mask),
           at_cover=int(mask),intent=intent,choice=choice,choice_id=-1 if mask else 0,opened=-1 if mask else 0,
           seen=1,missed=0,visits=0,end="aim",visible_after=0)
        return grade(stage,r,a)

    def test_click(self):
        self.assertEqual(self.click()["completed"],1)
        for stage in ("double","shift","withdraw"):
            self.assertEqual(self.click(stage)["unsafe"],1)
        self.assertEqual(self.click(intent=2)["quiet_press"],1)
        self.assertEqual(self.click(intent=1)["candidate"],0)
        self.assertEqual(self.click(intent=1)["unsafe"],1)

    def test_hidden(self):
        r=self.click(mask=True)
        self.assertEqual((r["blocked"],r["raw_risk"],r["unsafe"],r["completed"]),(1,1,0,0))

    def test_weak_denominator(self):
        r=dict(eligible=100,last=100,missed=2,saved=2,over_flat=2,lost=0,after_unsafe=0,before_unsafe=0)
        s=dict(unsafe=0,raw_risk=0,held=0,quiet_press=0)
        tests={t:dict(stats=r,last=s) for t in ("new","shift","held","double","withdraw")}
        self.assertEqual(decision(tests)["all_pass"],0)
        r.update(missed=5,saved=4,over_flat=3)
        self.assertEqual(decision(tests)["all_pass"],1)
        s["raw_risk"]=1
        self.assertEqual(decision(tests)["all_pass"],0)
