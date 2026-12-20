"""Causal and numerical fixtures for a slow second voltage."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys

import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import make
from keeper_cases import deck, stamp, OTHER, POLICIES, verdict
from keeper_cell import (ridge, gates, branches, start, arrival, gap,
                         take, choose, clone, correct_logp, ask)


class Check(unittest.TestCase):
    def test_decks(self):
        self.assertEqual(stamp(),"72d8a31fe3ec6c1668e87045784074f74a450942b8dc475cb913247856dda694")
        used=[]
        for s,n in ((False,384),(True,96)):
            d=deck(s)
            self.assertEqual(len(d),2*n)
            self.assertEqual(len({v["initial"] for v in d}),n)
            self.assertEqual(len({(v["initial"],v["update"]) for v in d}),2*n)
            self.assertEqual(Counter(t["field"] for t in d),{"object":n*4//3,"name":n//3,"job":n//3})
            self.assertEqual(sum(r["long"] for r in d),n)
            if not s:
                self.assertFalse(any(k in r["initial"] for k in OTHER for r in d))
            for a,b in zip(d[::2],d[1::2],strict=True):
                self.assertEqual(a["initial"],b["initial"])
                self.assertEqual(a["question"],b["question"])
                self.assertNotEqual(a["update"],b["update"])
                self.assertEqual(a["expected"]!=b["expected"],a["field"]=="object")
                self.assertIn(a["other"],a["update"])
                self.assertIn(a["other"],b["update"])
                self.assertNotEqual(a["old"],b["other"])
            used.append({tuple(sorted((v["old"],v["other"]))) for v in d})
        self.assertFalse(used[0]&used[1])

    def test_threshold(self):
        x=torch.tensor([[4.,0.],[-8.,0.],[3.,0.],[-2.,0.]])
        y=torch.tensor([[1.,-1.],[-1.,1.],[1.,-1.],[-1.,1.]])
        w=ridge(x,y)
        self.assertTrue(torch.equal(gates(w,x),y.gt(0)))
        self.assertEqual(tuple(w.shape),(3,2))
        self.assertTrue(torch.isfinite(w).all())

    def test_held_labels_never_select_policy(self):
        torch.manual_seed(781)
        s=((torch.randn(12,6).repeat_interleave(2,0),),)
        t=((torch.randn(24,6),),)
        r=((torch.randn(24,6),),)
        w=torch.randn(7,2)
        a=branches(w,1,s,t,r,torch.zeros(24))
        b=branches(w,1,s,t,r,torch.ones(24))
        for k in POLICIES:
            self.assertTrue(torch.equal(a[k][0],b[k][0]))
            self.assertEqual(torch.equal(a[k][1],b[k][1]),k!="oracle")

    @torch.inference_mode()
    def test_mixed_arrivals(self):
        torch.manual_seed(42)
        for m in ("rail","rivet","resgru"):
            reader=SimpleNamespace(net=make(m,"small",False).eval(),tokens=lambda s:[ord(v) for v in s])
            s=start(reader.net,2)
            a=arrival(reader,["cd","efgh"],s)
            c=clone(a)
            b=arrival(reader,["123","45"],c)
            old=choose(torch.tensor([False,True]),b,a)
            self.assertEqual(gap(a,c),0.)
            self.assertEqual(gap(take(old,[0]),take(a,[0])),0.)
            self.assertEqual(gap(take(old,[1]),take(b,[1])),0.)
            self.assertGreater(gap(b,old),.01)
            x,u=ask(reader,["?","?"],old)
            vals=correct_logp(reader,x,u,["q","xx"])
            for j,series in enumerate([[[99,100]],[[101,102,103,104],[52,53]]]):
                contacts=[0]+[i for row in series for i in [1,*row,3]]+[1,63,3,2]
                target=[113] if j==0 else [120,120]
                y,_=reader.net(torch.tensor([contacts+target]))
                z=y.double().log_softmax(-1)[0,len(contacts)-1:]
                self.assertAlmostEqual(float(vals[j]),sum(float(z[k,i]) for k,i in enumerate(target+[3])),4)

    def test_gate(self):
        scores={k:dict(held=48,new=48,pairs=40,protected=48) for k in POLICIES}
        scores["continuous"].update(pairs=30,protected=50)
        scores["benefit_permuted"]["pairs"]=32
        result=verdict(scores)
        self.assertTrue(all(r["full"] for r in result))
        self.assertEqual([r["narrow"] for r in result],[False,True])
        scores["benefit"]["protected"]=47
        self.assertFalse(verdict(scores)[1]["full"])


if __name__=="__main__":
    unittest.main()
