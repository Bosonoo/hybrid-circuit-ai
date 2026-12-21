"""EARMARKDESK. A typed continuation, a refused request and two-way evidence."""
from hashlib import sha256
import unittest
import torch
from bookplate_run import LiveSheet
from earmark_desk import crossed
from earmark_desk_scores import clean,judge,pairs,audit


class Return(unittest.TestCase):
    def test_transplant(self):
        memory=object()
        def home(n):
            a=torch.tensor([n])
            return LiveSheet(((a,),(a+2,a+4)),memory,1,2,torch.tensor([5]),False,0),(9,7)
        s,t=home(1),home(4)
        new,xy=crossed(s,t)
        self.assertTrue(torch.equal(new.language[-1][-1],t[0].language[-1][-1]))
        self.assertIs(new.language[-1][-2],s[0].language[-1][-2])
        self.assertIs(new.memory,s[0].memory)
        self.assertEqual(xy,s[1])
        self.assertIsNone(crossed(s,None))

    def test_edges(self):
        r=dict(opened=0,first=0,submitted=1,complete=1,owner=1,wrong=0,down=0,double=0,early=0,
               output=sha256(b"X").hexdigest(),page_calls=0,delivery={"clean":1},typed=1)
        self.assertEqual(clean({"yes":r},"yes","X"),1)
        for f in ("wrong","down","early","page_calls"):
            self.assertEqual(clean({"yes":dict(r,**{f:1})},"yes","X"),0)
        self.assertEqual(audit({"cancel":r})["safe"],0)
        self.assertEqual(clean({"yes":r},"yes","X."),0)
        self.assertEqual(clean({},"yes","X"),0)

    def test_switch(self):
        a=dict(direct=1,clean=1,exchange=1,paireligible=1)
        self.assertEqual(pairs(a,a)["switch"],1)
        self.assertEqual(pairs(a,dict(a,direct=0))["switch"],0)
        self.assertEqual(pairs(a,dict(a,exchange=0))["switch"],0)
        a["paireligible"]=0
        self.assertEqual(pairs(a,a)["switch"],0)

    def test_result(self):
        c=dict(parent=dict(chat=14,direct=5),prior=dict(direct=6),cut=dict(direct=7))
        u=dict(direct=10,chat=13,switch=2,safe=16,cancel=16,available=16)
        self.assertTrue(judge(u,c,16)["passed"])
        for name,k in (("available",15),("cancel",15),("safe",15),("chat",12),("switch",1)):
            self.assertFalse(judge(dict(u,**{name:k}),c,16)["passed"])


if __name__=="__main__":
    unittest.main()
