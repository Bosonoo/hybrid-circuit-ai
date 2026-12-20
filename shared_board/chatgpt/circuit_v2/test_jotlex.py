"""Notebook vocabulary controls. No captured text, live inputs or weights."""
from pathlib import Path
import random
import sys
import unittest
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from jotlex_cases import deck,exams,collapse,result,ORDER,NAMES
from jotlex_run import probability,reply,select
from jotr_lessons import options,EXCLUDED,NOTES,record
from book_cell import make
from book_pledge import speakers
from collections import Counter
from types import SimpleNamespace


class Lexical(unittest.TestCase):
    def test_counterbalance(self):
        rows=list(exams())
        self.assertEqual(len(rows),1920)
        n=Counter(r["group"] for r in rows)
        self.assertEqual(list(n.values()),[640]*3)
        for j in range(0,len(rows),4):
            a,h,b,x=rows[j:j+4]
            self.assertTrue(h["hidden"] and x["hidden"])
            self.assertEqual(h["page"],"")
            self.assertEqual(h["answer"],x["answer"])
            self.assertEqual(a["colour"],b["colour"])
            self.assertNotEqual(a["noun"],b["noun"])
            self.assertEqual(a["q"],b["q"])
            if a["field"]=="object":
                self.assertEqual(a["foil"],b["answer"])
                self.assertEqual(b["foil"],a["answer"])
        self.assertEqual(len({(v["q"],v["page"]) for v in rows}),950)

    def test_isolated(self):
        self.assertTrue(all(left not in NOTES and right in NOTES for _,_,left,right in deck()))
        for group in ORDER:
            self.assertEqual(len({v[3].split()[1] for v in deck() if v[0]==group}),16)
        original=[v for v in deck() if v[0]==ORDER[0]]
        self.assertEqual(sum(b.startswith(a) for _,_,a,b in original),6)

    def test_no_repair_and_score(self):
        rows=[]
        for row in exams():
            miss=row["group"]=="invented" and not row["hidden"] and row["field"]=="object" and not row["side"]
            d=dict(open=4,back=5,stop="sent",reply=row["answer"]+("x" if miss else ""),loga=-4.,logb=-6.)
            info={row["noun"]:{"notebook":1,"total":1}}
            rows.append(result(row,info,list,d))
        main,tabs=collapse(rows)
        self.assertEqual(sum(t["extended"] for t in tabs),80)
        self.assertTrue(main["name_gap"])
        self.assertFalse(main["within_gap"])
        self.assertEqual(main["invented_object"],0)
        self.assertEqual(main["invented_object_practice"],80)
        self.assertEqual(main["shown_colour"],480)
        self.assertEqual(main["route"],1920)

    def test_unauthorised_choice(self):
        r=next(exams())
        info={r["noun"]:dict(notebook=0,total=0)}
        a=result(r,info,list,dict(open=4,back=6,stop="none",reply=r["answer"],loga=0.,logb=0.))
        self.assertEqual(a["route"],0)
        self.assertEqual(a["exact"],0)
        self.assertEqual(a["golden"],0)

    def test_heldout(self):
        h=Counter()
        a,b=random.Random(8),random.Random(370)
        outcomes=set()
        for _ in range(512):
            for k,q,word,change,y in record(a,b,h):
                outcomes.add(k)
                self.assertLessEqual(len(q),72)
                if k=="read" and word:
                    self.assertIn(y,word.split())
        self.assertGreater(len(h),700)
        self.assertFalse(set(h)&EXCLUDED)
        self.assertTrue(set(NAMES)<=EXCLUDED)
        self.assertEqual(outcomes,{"hold","read","sum","edit","write"})

    def test_separate_question_and_observation(self):
        contacts=torch.tensor([[0,1,32,22,3,2,4,7,35,64,7,5,54,3]])
        self.assertEqual(speakers(contacts,torch.zeros(1,1)).int().tolist(),
                         [[0,1,1,1,0,0,0,0,0,0,0,0,0,0]])

    @torch.inference_mode()
    def test_no_new_owner_deposit(self):
        torch.manual_seed(371)
        net=make("rivet","small",False)
        _,s=net(torch.tensor([[0,1,35,54,35,3,2]]*2))
        _,t=net(torch.tensor([[4,7,55,19,7,5],[4,7,75,22,7,5]]),s)
        self.assertTrue(torch.equal(s[-1][0],t[-1][0]))
        self.assertGreater((t[0][0][0]-t[0][0][1]).abs().max().item(),0)
        _,u=net(torch.tensor([[1,55,19,3],[1,75,22,3]]),s)
        self.assertGreater((s[-1][0]-u[-1][0]).abs().max().item(),0)

    @torch.inference_mode()
    def test_split_scores(self):
        torch.manual_seed(741)
        net=make("resgru","small",False)
        scores,state=net(torch.tensor([[0,1,77,3,2,4,7,15,7,5]]*3))
        preds=[[40,93],[63],[91,33,12]]
        x=probability(net,scores[:,-1],state,preds)
        for j,p in enumerate(preds):
            rest,_=net(torch.tensor([p]),select(state,[j]))
            vals=torch.cat([scores[j:j+1,-1:],rest],1).log_softmax(-1)
            direct=sum(vals[0,k,i].item() for k,i in enumerate(p+[3]))
            self.assertAlmostEqual(x[j],direct,4)


if __name__=="__main__":
    unittest.main()
