"""Fictional minimal counterexamples. No model checkpoint, names or training data needed."""
import unittest
from collections import defaultdict
import torch
from tailpiece_cases import stories,COUNT,FORK
from tailpiece_run import apply
from tailpiece_scores import compact,grouped,early_decision,grade


def result(text,end=1):
    return dict(text=text,stop=end,pieces=24 if not end else 2)


def event():
    d=next(stories([("Abc","Abcd")]))
    return d["versions"]


class Net:
    def __call__(self,u,old=None):
        x=u.sum(1)
        w=torch.zeros_like(x) if old is None else old[0][0]
        return u,((x+w,),)


class TestTailpiece(unittest.TestCase):
    def test_alternatives(self):
        a,b,c=event()
        self.assertEqual((a["target"],b["target"],c["target"]),("Abc","Abcd","Abc"))
        r=dict(name=result("Abcd!"),object=result(a["thing"]),line=result("Abcd left home."))
        v=compact(r,a)
        self.assertEqual((v["name"],v["other"],v["object"],v["line"]),(0,1,1,0))
        self.assertEqual(compact(r,b)["line"],1)
        self.assertEqual(compact(dict(r,line=result("Abcd saw Abc.")),b)["line"],0)
        self.assertEqual(compact(dict(r,line=result("Abcd left home.",0)),b)["line"],0)
        self.assertEqual(compact(dict(r,name=result("Abcd",0)),b)["name"],0)
        self.assertEqual(compact(dict(r,line=result("Abcd left")),b)["line"],0)
    def test_joint(self):
        g=[dict(pair=j,side=a,fork=f,name=1,object=1,line=1,other=0,competing=0,blanks=0)
           for j in range(COUNT) for a in range(2) for f in FORK]
        self.assertEqual(grouped(g)["strict"],COUNT)
        g[0]["object"]=0
        g[-1]["line"]=0
        h=grouped(g)
        self.assertEqual((h["pairs"],h["strict"]),(COUNT-1,COUNT-2))
        g[1]["fork"]=g[0]["fork"]
        with self.assertRaises(AssertionError):
            grouped(g)
    def test_variable(self):
        model=Net()
        base=apply(model,[[0,2],[3,5,7],[0,1]])
        v=apply(model,[[1,2],[1],[2,2]],base)
        self.assertEqual(base[0][0].tolist(),[2,15,1])
        self.assertEqual(v[0][0].tolist(),[5,16,5])
    def test_restrict(self):
        first=dict(early=1,late=1,job=1,item=1,adequate=1,union_pass=1,studied_pass=1,foil=0)
        rows=dict(draft=dict(submitted=1,switched=0,ok=1),item=dict(submitted=1,switched=0,ok=1))
        base=[(dict(first,early=1-i%2),rows) for i in range(4)]
        new=[(first,rows)]*4
        self.assertEqual(grade(base,new)["narrow"],1)
        new[1]=(dict(first,union_pass=0),rows)
        self.assertEqual(grade(base,new)["narrow"],0)
        new[1]=(first,dict(rows,item=dict(rows["item"],ok=0)))
        self.assertEqual(grade(base,new)["answers_lost"],1)
    def test_full_gate(self):
        best=dict(pairs=9,strict=6,short=8,object=66,renames=1,rename_line=2)
        others={a:dict(best,pairs=7,short=6) for a in ("muted","full","turned","lag","never")}
        t=defaultdict(list)
        early_decision(t,{},dict(others,select=best))
        self.assertEqual(t["transfer"][-1]["specific"],1)
        early_decision(t,{},dict(others,select=dict(best,renames=2)))
        self.assertEqual(t["transfer"][-1]["passed"],0)


if __name__=="__main__":
    unittest.main()
