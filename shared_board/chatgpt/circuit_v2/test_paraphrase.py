"""The new query must not change a bank, a proposal or the inherited computation."""
from pathlib import Path
import sys
from unittest import TestCase
import unittest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paraphrase_fit import (MODES,Tape,build,step,objective,freeze,stamp,SEAL,order,
   NACC,UPDATES,GROUP,EPOCHS,KEYS,WIDTH,VAL,N,A,readout)
from dovetail_cell import Contacts,FEATURE,SITES,C
from dovetailr_cases import ASK as other
from paraphrase_cases import ASK,BLIND


class Lesson(TestCase):
    def test_held(self):
        lessons,tests,seal=freeze()
        self.assertEqual(stamp(seal),SEAL)
        self.assertEqual(ASK,other)
        self.assertEqual(len(lessons),2304)
        self.assertEqual(sum(len(g) for g in tests.values()),3856)
        a,b=BLIND
        for x,y in zip(tests[a],tests[b],strict=True):
            self.assertEqual(x["texts"],y["texts"][::2])
            self.assertEqual(x["answer"],y["answer"])
        for i in range(1,4):
            seq=order(i)
            self.assertEqual(seq.shape,(UPDATES,GROUP))
            self.assertTrue(torch.equal(seq.reshape(EPOCHS,-1).sort(-1).values,
                torch.arange(NACC).expand(EPOCHS,-1)))

    def data(self,on):
        n=GROUP
        f=torch.randn(n,6,2*WIDTH)
        v=torch.randn(n,6,KEYS,VAL)*.1
        gold=torch.randint(0,A,(n,6,N))
        t=torch.randn(n,3,KEYS).softmax(-1)
        use=torch.full((n,),on)
        return Tape(f,v,gold,t,use)

    def test_matched(self):
        torch.set_num_threads(1)
        torch.manual_seed(2346)
        base=Contacts("both").eval().requires_grad_(False)
        idx=torch.arange(GROUP)
        for valid in (False,True):
            data=self.data(valid)
            records=[]
            for mode in MODES:
                model,optimizer=build(base)
                row=step(model,optimizer,data,idx,mode,1)
                records.append(row)
            self.assertEqual(len({r["spelling"] for r in records}),1)
            self.assertEqual(len({r["weights"] for r in records}),3 if valid else 1)
            self.assertEqual(records[0]["total"],records[0]["spelling"])
            self.assertEqual(records[0]["alignment"],records[1]["alignment"])
            if valid:
                moved=data._replace(source=data.source.roll(1,1))
                a=objective(base.ask,moved,"paired",idx)
                b=objective(base.ask,data,"shuffled",idx)
                self.assertTrue(torch.equal(a[0],b[0]))
                self.assertEqual(a[1],b[1])

    def test_stable(self):
        torch.manual_seed(166)
        m=Contacts("both").eval().requires_grad_(False)
        x=torch.randn(6,SITES,FEATURE)
        x[...,2*C:2*C+A]=0
        x[...,2*C]=1
        prior=torch.randn(6,KEYS,VAL)
        a=m(x,prior)
        q=m.activity(x)
        self.assertTrue(torch.equal(a[1],readout(a[2],q.query)))
        m.ask.weight.add_(.24*torch.randn_like(m.ask.weight))
        b=m(x,prior)
        self.assertTrue(torch.equal(a[0],b[0]))
        self.assertTrue(torch.equal(a[2],b[2]))
        self.assertFalse(torch.equal(a[1],b[1]))


if __name__=="__main__":
    unittest.main()
