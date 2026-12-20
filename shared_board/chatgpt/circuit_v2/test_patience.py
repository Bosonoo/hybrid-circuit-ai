import unittest
import torch

from nickname_cell import settle
from nickname_world import groups
from patience_world import acceptable,make,seal
from patience_run import chosen,curve,optimum
from patience_cell import relax
from patience_scores import allocation


class TimeToWrite(unittest.TestCase):
    def test_decks(self):
        m=make()
        self.assertEqual(seal(),dict(train="08dd65e0854756c68220d474e4208b98903282a1a0c9f3d25f02a9a463a5eb39",
                                    test="abf80ecbccceb8d8ab920d0abe422d98b91a282ee666791eea11ba09140e8af6"))
        histories=list(groups())+m["train"]+m["test"]
        self.assertEqual(len({x for d in histories for x in d["aliases"]}),3*len(histories))
        self.assertEqual(len({x for d in histories for x in d["people"]}),5*len(histories))
        self.assertTrue(all(acceptable(d["label"],*d["aliases"]) for d in histories))
        self.assertFalse(any(d["condition"]=="transfer" or d["label"]=="outer" for d in m["train"]))

    def test_pause_equals_fixed_prefix(self):
        x=torch.eye(9)[:3]
        x[1,0]=.5
        t=torch.eye(8)[[1,2,0]]
        a=torch.zeros(8,9)
        last=10.
        for k,y,residual in relax(a,x,t):
            self.assertTrue(torch.equal(settle(a,x,t,k),y))
            self.assertAlmostEqual(float((y@x.T-t.T).norm(dim=0).max()),residual)
            self.assertLessEqual(residual,last+1.e-6)
            last=residual

    def test_cost_and_ties(self):
        row=dict(residual=[.3,.1]+[0.]*14,hits=[2,5]+[5]*14)
        self.assertEqual(chosen(row,.3),1)
        self.assertEqual(chosen(row,.2),2)
        self.assertEqual(chosen(dict(residual=[1.]*16),.2),16)
        self.assertEqual(optimum(curve([row]))["setting"],10)

    def test_rotated_allocation_never_gets_more_work(self):
        rows=[dict(chosen=k,hits=[5*int(j>=k) for j in range(1,17)]) for k in [1,1,8]*24]
        panel,shifts=allocation(rows)
        self.assertEqual((len(shifts),panel["proposals"],panel["cycles"]),(71,360,240))
        self.assertTrue(panel["useful"])
        self.assertEqual(panel["match"],4)
        self.assertEqual(panel["equal"],240)
