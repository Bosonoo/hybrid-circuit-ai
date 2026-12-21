"""Tiny tests of the three PROOFWORD contacts, no checkpoint or held text needed."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proofword_cell as cell
import proofword_open as step
import proofword_scores
import proofword_read_scores
from types import SimpleNamespace


class Tiny:
    def __init__(self):
        self.words={8:" A",9:"b",10:" baz",11:"7",12:"."}
        self.net=SimpleNamespace(embedding=SimpleNamespace(weight=torch.ones(4096,80)))

    def decode(self,ids):
        return "".join(self.words[i] for i in ids)


class TestTrigger(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.mask=torch.zeros(4096,dtype=torch.bool)
        self.mask[[3,8,9,10,11,12]]=True
        self.pins=cell.pins(Tiny(),self.mask)
        self.x=torch.zeros((3,4096))
        self.x[:,1]=100.
        self.u=torch.tensor([.01,.22,.4],dtype=torch.float64)
        self.prior=torch.tensor([8,9,10])

    def test_exact_proposal(self):
        x,q=cell.activity(self.x,self.mask,self.pins,self.prior,self.u)
        self.assertEqual(q.tolist(),[3,8,9])
        self.assertTrue(torch.equal(q,step.step_choice(self.x,self.mask,self.u)[0]))
        self.assertEqual(x["attempt"].shape,(3,88))
        self.assertEqual(x["attempt"][:,-1].tolist(),[0.,0.,1.])
        self.assertEqual(x["attempt"][:,84].tolist(),[1.,0.,0.])
        self.assertEqual(x["attempt"][:,-2].tolist(),[1.,1.,1.])
        self.assertTrue(torch.allclose(x["expected"][:,-1],torch.full((3,),1/6,dtype=torch.float64)))
        self.assertFalse(torch.equal(x["attempt"],x["shuffled"]))

    def test_isolation(self):
        def readout(u):return cell.activity(self.x,self.mask,self.pins,self.prior,u)[0]
        a,b=readout(self.u),readout(1.-self.u)
        self.assertTrue(torch.equal(a["expected"],b["expected"]))
        for k in cell.ARMS:
            self.assertTrue(torch.equal(a[k][:,:78],a["attempt"][:,:78]))
        self.assertFalse(torch.equal(a["attempt"],b["attempt"]))
        self.prior[:]=11
        self.assertEqual(float(readout(self.u)["attempt"][:,-1].sum()),0.)

    def test_need(self):
        for index,desired,value,at in ((1,8,0,-1),(1,9,1,1),(-1,0,0,-1)):
            y,n=cell.labels(torch.tensor([3,8,9]),index,desired)
            self.assertEqual((float(y.sum()),n),(value,at))

    def test_previous_check_and_stops(self):
        w=dict(arm="attempt",w=[0.]*88+[4.],threshold=.5)
        receipt=torch.tensor([[0.],[1.],[0.]])
        live=torch.tensor([True,True,False])
        _,_,want,q=step.request(self.x,receipt,live,w,self.mask,self.pins,self.prior,self.u)
        self.assertEqual(want.tolist(),[True,False,False])
        self.assertEqual(q.tolist(),[3,8,9])

    def test_verdict(self):
        from proofword_verdict import headway
        rows={a:{s:dict(hit=n,gate=int(n>=12),false=int(n==9))
                         for s in cell.SPLITS} for a,n in zip(cell.ARMS,(8,9,13),strict=True)}
        check=headway(rows)
        self.assertEqual([check["ready"],check["advantage"]],[1,1])
        s=cell.SPLITS[-1]
        self.assertEqual(check[s+"_gain"],4)
        rows["expected"][s]["hit"]=10
        self.assertEqual(headway(rows)["advantage"],0)
        rows["expected"][s]["hit"]=8
        rows["attempt"][s]["false"]=1
        self.assertEqual(headway(rows)["advantage"],0)

    def test_grading(self):
        data=[(torch.tensor([[0.],[2.]],dtype=torch.float64),torch.tensor([0.,v]),n)
                              for v,n in ((1.,1),(0.,-1),(0.,-1))]
        scores,_=cell.stats(data,[3.,-1.],.5,[1,1,-1])
        self.assertEqual([scores[x] for x in ("hit","false","unneeded","elsewhere","gate")],[1,2,1,1,0])


if __name__=="__main__":
    unittest.main()
