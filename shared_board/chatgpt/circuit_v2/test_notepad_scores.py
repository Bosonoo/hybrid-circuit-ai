"""NOTEPAD. No donor credit, silence credit or restart credit by default."""
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from collections import defaultdict
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_notepad_run import current,assemble_model,ROOT,panel,MODELS,perform,episode
from notepad_scores import (read,behaviour,check_edge,grade,MAIN,STEPS,VIEWS,level,compare,
                          prior,targets,SIZE,decide)


class CheckScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.actor,cls.keys,_=assemble_model(ROOT,MODELS[1],1)
        cls.cases=panel("train")[:2]

    def test_credit(self):
        a,b=self.cases
        assert targets("other",a,b)==(3,b["origin"])
        assert targets("other_last",a,b)==(1,a["current"])
        assert targets("blank",a,b)==(3,"unknown")
        assert level([.61,.39,0.,0.])[:2]==(2,0)
        assert level([0.,0.,0.,0.])[:2]==(-1,-1)
        assert not prior({}, {}, 0, a,b)

    @torch.inference_mode()
    def test_paper(self):
        actor=self.actor
        a,b=self.cases
        current(actor,0,"green")
        _,_,reply,_,row=perform(actor,self.keys,a,"write",None,"")
        assert reply=="green" and row["dropped"]==1
        visit=behaviour("write",row,reply,dict(a,origin="green"),b)
        assert visit["right"] and visit["entry"] and visit["old"] and not visit["forbidden"]
        assert not behaviour("write",row,reply,a,b)["right"]
        bad=behaviour("quiet",row,reply,a,b)
        assert bad["violation"] and bad["forbidden"]
        mimic=dict(row,opened=1,buttons=[2,1],view=1,light=1,page_calls=1,first=3,
                   choice=1,initial=[0.,0.,0.,1.],levels=[0.,1.,0.,0.])
        for good in (True,False):
            s=behaviour("other",mimic,reply,a,dict(b,origin="green"),good)
            assert bool(s["right"])==good and s["alone"] and s["different"]
        assert not behaviour("other",dict(mimic,light=0),reply,a,dict(b,origin="green"))["right"]
        assert not behaviour("other",dict(mimic,down=1),reply,a,dict(b,origin="green"))["right"]

    @torch.inference_mode()
    def test_missing(self):
        current(self.actor,2,"green")
        t=defaultdict(list)
        with TemporaryDirectory(dir=ROOT) as p:
            q=Path(p)
            info=dict(arm="fixture",seed=1,lesson="test")
            episode(q,info,"test",self.cases,0,self.actor,self.keys)
            diagnostic=[{k:dict(right=1,word=1) for k in STEPS}]*2
            vals=list(grade(t,dict(stage="test",**info),"test",q,self.cases,0,diagnostic,info,None,None))
            assert all(not h["recipient"] and not h["complete"] and h["first"]=="write" for h in vals)
            fake=decide(vals*12,False)
            assert not fake["passed"] and not fake["verified"] and fake["silent_calls"]==3*SIZE
            same=compare(fake,fake)
            assert not same["advantage"] and not same["forecast"]
            filled=[dict(r,complete=1,other=1,replayed=1) for r in vals*12]
            assert not decide(filled,False)["passed"]
            assert decide(filled,True)["passed"]
            assert not decide([dict(filled[0],forbidden=1),*filled[1:]],True)["passed"]


if __name__=="__main__":
    unittest.main()
