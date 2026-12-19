from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

from keel_run import intervene
from keel_cases import DURATIONS,samples,stamp
from keel_scores import panel
from moor_scores import contrast,RETENTION
from reading_copy import marked
from vocabulary_audit import occurrences


class Alphabet:
    def __init__(self):
        self.words=["I'll wait.","Unknown."]

    def reply(self,word):
        if word not in self.words:
            self.words.append(word)
        return dict(n=1,reason="end",text=[self.words.index(word)+8])

    def decode(self,row):
        return self.words[row[0]]


def fixture(codec):
    empty=[codec.reply("Unknown.") for i in range(64)]
    histories=[empty,empty,[codec.reply("I'll wait.")]*64,empty,empty]
    doc=dict(run="unit",weights="dummy",slots=64,packet=stamp(),updates=0,device=False,
             replies=histories,panels={},seconds=1.)
    for level in DURATIONS:
        trials=list(samples(level))
        doc["panels"][level]=dict(
            proof=dict(sha="0"*64,bytes=1,initial=0,after=0,mismatch=0),
            answers=dict(live=[[codec.reply(z["target"][i]) for z in trials] for i in [0,1]],
                         dry=[empty,empty],swap=[[codec.reply(z["target"][1-i]) for z in trials] for i in [0,1]]))
    return doc


def mock():
    return dict(first=1,config=dict.fromkeys(("origin","seed","count","data","target","peak","interval",
             "length","batch","shares"),1),last=18000,replay=True,run="ref",short=12,middle=7,long=2,candid=4,
             **{k:set() for k in ("old","new","risk","north_hazard","promise")},**RETENTION)


class TestKeel(unittest.TestCase):
    def test_output(self):
        c=Alphabet()
        record=fixture(c)
        table,answers=panel(record,c)
        self.assertEqual(len(answers),576)
        self.assertTrue(all(row["restart"] for row in table))
        self.assertEqual([row["pairs"] for row in table],[32,0,0]*3)
        self.assertEqual([row["switched_first"] for row in table],[0,64,0]*3)
        record["panels"]["long"]["answers"]["live"][1][1]=c.reply("Unknown.")
        record["panels"]["short"]["proof"]["mismatch"]=1
        table,_=panel(record,c)
        self.assertEqual(table[6]["pairs"],31)
        self.assertEqual(table[6]["with_wait"],31)
        self.assertFalse(table[0]["restart"])
        record["panels"]["long"]["answers"]["live"][0][0]["text"]=[2]
        self.assertRaises(AssertionError,panel,record,c)

    def test_swap(self):
        slow=torch.arange(48).view(4,-1)
        lag=torch.arange(12).view(4,-1)
        source=((torch.ones(4,1),lag),(slow,lag))
        other=intervene(source,"swap")
        self.assertTrue(torch.equal(other[-1][0],slow[[1,0,3,2]]))
        self.assertIs(other[-1][1],lag)
        self.assertIs(other[0],source[0])
        self.assertTrue(torch.equal(intervene(other,"swap")[-1][0],slow))
        self.assertTrue(torch.equal(intervene(source,"dry")[-1][0],torch.zeros_like(slow)))
        self.assertEqual(slow.sum().item(),1128)

    def test_decision(self):
        parent=mock()
        test=dict(mock(),long=8,short=10,candid=12,turns=95)
        self.assertTrue(contrast(test,parent)["passed"])
        for key,value in (("long",7),("short",9),("candid",11),("last",17000),("replay",False),("turns",94),
                          ("old",{2}),("new",{7}),("promise",{2}),("north_hazard",{8})):
            self.assertFalse(contrast(dict(test,**{key:value}),parent)["passed"],key)

    def test_private_markup(self):
        body="<script>alert(9)</script> "+("zero one "*9)
        display=marked(body,{"shard":[[0,13],[9,21]]})
        self.assertNotIn("<script>",display)
        self.assertEqual(display.count("<mark>"),1)
        self.assertRaises(ValueError,marked,body,dict(bad=[[0,1000]]))
        self.assertEqual(occurrences(b" mel mel melly mel ","Mel"),3)


if __name__=="__main__":
    unittest.main()
