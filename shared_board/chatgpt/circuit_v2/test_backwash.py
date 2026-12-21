"""Shapes, group swaps, accounting and score control without a trained writer."""
import unittest
from types import SimpleNamespace
import torch
from backwash_cell import groups,choices,exchange,movement
from backwash_run import decide,assessment,score,scenes


class Dynamics(unittest.TestCase):
    def test_partition(self):
        z=torch.zeros
        base=SimpleNamespace(depth=1,d=2,deposit=1,layers=[SimpleNamespace(leak=torch.tensor([-2.,6.]))])
        a=((z(12,2),z(12,2)),(z(12,6144),z(12,1)),(z(12,6144),z(12,32)),
           (z(12,128),z(12,128),z(12,1),z(12,1)))
        b=tuple(tuple(torch.ones_like(v) for v in x) for x in a)
        spec=groups(base,a)
        moved=lambda first,k:exchange(first,b,spec,k)
        self.assertEqual(moved(a,"slow")[0][0][0].tolist(),[0.,1.])
        self.assertEqual(moved(a,"fast")[0][0][0].tolist(),[1.,0.])
        s=moved(a,"protected")
        self.assertEqual(movement(a,s,spec)[1],[12416]*12)
        self.assertEqual(movement(a,moved(a,"rest"),spec)[1],[0]*12)
        self.assertTrue(all(not d["changed"] for d in movement(moved(s,"rest"),b,spec)[0]))
        self.assertEqual(len(choices(spec)),9)

    def test_gru(self):
        z=torch.zeros
        base=SimpleNamespace(depth=1,d=2,blocks=[1])
        a=((z(12,2),),(z(12,128),z(12,128),z(12,1),z(12,1)))
        spec=groups(base,a)
        candidates=choices(spec)
        self.assertIn("goal",candidates)
        self.assertIn("recurrent",candidates)
        self.assertNotIn("slow",candidates)
        self.assertNotIn("rolling",candidates)

    def test_full_control(self):
        def answer(x):
            return dict(text=x,reason="end",blocked=0)
        people=[answer(x["name"]) for x in scenes()]
        left=[[answer(x["alt"]) for x in scenes()],people]
        right=[[answer(x["obj"]) for x in scenes()],people]
        self.assertTrue(all(x["obj"] for x in score(left,"change")))
        self.assertFalse(any(x["obj"] for x in score(right,"change")))
        rec=[]
        book={}
        for site in ("before","question"):
            for k in ("direct","own"):
                for m in ("unchanged","all","rest","protected"):
                    rec.append(dict(site=site,history="change",from_state=k,mode=m))
                    data=left if (k=="direct")^(m in ("all","rest")) else right
                    book["_".join(["change",site,k,m])]=data
        result=decide(assessment(rec,book),[dict(site="before",changed=0)])
        self.assertEqual(result["losses"],12)
        self.assertEqual(result["late_rest"],12)
        self.assertEqual(result["late_stored"],0)
        self.assertEqual(result["backed"],1)


if __name__=="__main__":
    unittest.main()
