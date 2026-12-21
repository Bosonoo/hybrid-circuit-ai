"""Mechanism checks for WATERLINE. No data or checkpoints."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waterline as w


class Tests(unittest.TestCase):
    def test_copy(self):
        gen=torch.Generator().manual_seed(19701)
        x=torch.randn((12,4096),generator=gen)
        mask=torch.ones(4096,dtype=torch.bool)
        mask[4]=False
        x[:,4]=1000
        y=x.clone()
        features=torch.cat((torch.zeros(12,2).double(),w.levels(x,mask)),1)
        for k,sign in [(2,1.),(6,-1.)]:
            weights=[0.]*8
            weights[k]=1.
            data=w.sweep(features,x,mask,weights)["data"]
            assert len(data)==5 and torch.equal(x,y)
            for a,b in zip(data,data[1:]):
                self.assertTrue(all(sign*u<sign*v for u,v in zip(a["voltage"],b["voltage"],strict=True)))
            self.assertEqual(data[2]["features"],features[:,2:].tolist())

    def test_tie_and_stop(self):
        x=torch.zeros(12,4096)
        mask=torch.zeros(4096,dtype=torch.bool)
        mask[3:5]=True
        f=torch.cat((torch.zeros(12,2).double(),w.levels(x,mask)),1)
        data=w.sweep(f,x,mask,[0.]*8)["data"]
        for m in data:
            self.assertTrue(all(t==0. for t in m["voltage"]))
            self.assertTrue(all(q[:4]==[.5,0.,.5,.5] for q in m["features"]))

    def test_credit_and_expected_value(self):
        a=[]
        b=[]
        for e in w.EVENTS:
            for p in w.FRESH:
                for j in range(24):
                    k=dict(panel=p,draw=j//12,j=j%12,event=e)
                    free=j>=12
                    pick=int(j<6)
                    a.append(dict(**k,changes=1,flip=1,forward=1,backward=0,reversal=0,shuts=pick,
                               opens=0,inspect_0=1,inspect_1=1,inspect_2=pick,inspect_3=0,inspect_4=0))
                    b.append(dict(**k,admit=pick,own=int(not free),direct=int(free),blank=int(free),
                               chosen=int(free or pick),helpful=int(not free),costly=int(free),
                               evidence=int(not free),own_reply="x",direct_reply="y"))
        scores=w.assess(a,b)
        self.assertEqual(scores["gate"]["both"],1)
        for r in scores["events"]:
            self.assertEqual(r["expected"],24)
            self.assertEqual(r["advantage"],12)
            self.assertEqual(r["correct_0"],24)
        for r in a:
            r.update(forward=0,backward=1,inspect_0=0,inspect_1=0,inspect_4=1)
        self.assertEqual(w.assess(a,b)["gate"]["both"],0)


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
